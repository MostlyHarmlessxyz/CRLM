"""M3 Consensus NMF ProgramDiscoverySpec with sigma_f Unscaling, Hungarian Alignment, and Scope Binding.

Implements V2.7 Master Specification §2.1 & Part 03 §3:
1. Within each outer training fold D_{-f} of `JointDev_5Fold`, sample up to 500 pure lineage
   cells per `(donor, tissue)` without replacement via `make_numpy_rng("nmf_sub", lineage, fold_f, donor_i, tissue_t)`.
2. Exclude `MT-*`, `RPS*/RPL*`, `HBA*/HBB*`, V(D)J variable genes (`IGHV/IGKV/IGLV/TRAV/TRBV/TRDV/TRGV`),
   and lineage gate-exclusion genes; select top 2,000 donor-equal-weight HVGs inside `G_gate`;
   record fold std `sigma_{f,g} = max(sd_c(x_{cg}), 1e-4)` and scale `X_f^{scaled} = X_f diag(sigma_f^{-1})`.
3. Run 20 restarts of `sklearn.decomposition.NMF(n_components=10, init='random',
   random_state=derive_seed32("nmf_run", lineage, fold_f, run_r), solver='cd',
   beta_loss='frobenius', max_iter=500, tol=1e-4)`.
4. L2-normalize within-fold factors, apply neighbor-outlier density filter, run pure-NumPy
   deterministic cosine K-Medoids seeded strictly with `derive_seed32("kmedoids", lineage, fold_f)`,
   and retain clusters with cosine silhouette >= 0.70.
5. CRITICAL `sigma_f` UNSCALING BEFORE CROSS-FOLD MATCHING:
     `h_{f,r,g}^{expr} = h_{f,r,g}^{scaled} * sigma_{f,g}`
     `w_{f,r} = h_{f,r}^{expr} / ||h_{f,r}^{expr}||_1`
6. Embed `w_{f,r}` into full `G_gate` space (`0.0` outside fold HVGs), Hungarian max-cosine
   match to Fold 1, retain programs matched in 5/5 folds with `min_{f=2..5} cos >= 0.75`.
7. Average aligned weights across 5 folds, take top 30 genes (tie-break lexicographically by
   gene name), L1-renormalize to `w_tilde_g^{(r)}`.
8. Complete Scope Binding Closure Rules (Branches A / B / C1 / C2) and zero-variance-safe `Z_Q`.
"""

from __future__ import annotations

import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from joblib import dump, load
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits

from crlm_v2.biology.reference_panel_hk import (
    CONF_SCORE_OK,
    ConfirmatoryLesionScore,
    aggregate_confirmatory_scores_by_patient,
    is_hsp_or_stress_gene,
    is_ribosomal_gene,
    score_confirmatory_program_lesion,
)
from crlm_v2.biology.subpop_spec import (
    BagSubpopEvaluation,
    CANONICAL_SUBPOP_ENUMS,
    LINEAGE_ALL_ENUM,
    SUBPOP_MEASURABLE,
    get_gate_exclusion_genes,
    get_priority_rank,
)
from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    is_excluded_train_axis_gene,
    normalize_bag_on_gene_axis,
)
from crlm_v2.infra.determinism import SEED32_MAX, derive_seed32, make_numpy_rng


# ---------------------------------------------------------------------------
# Constants (Part 03 §3 & Master §2.1)
# ---------------------------------------------------------------------------

NMF_MAX_CELLS_PER_DONOR_TISSUE: int = 500
NMF_N_HVG: int = 2000
NMF_SIGMA_FLOOR: float = 1e-4
NMF_N_COMPONENTS: int = 10
NMF_N_RESTARTS: int = 20
NMF_MAX_ITER: int = 500
NMF_TOL: float = 1e-4
NMF_OUTLIER_COSINE_DIST_MAX: float = 0.25
NMF_MIN_WITHIN_FOLD_SILHOUETTE: float = 0.70
NMF_MIN_CROSS_FOLD_COSINE: float = 0.75
NMF_TOP_GENES: int = 30

DEV_MIN_164_QUARTETS: int = 5
DEV_MIN_NONTIE_CONCORDANCE: float = 0.70
DEV_MAX_BG_RATIO: float = 0.50
DEV_MAX_CONFOUNDER_ABS_RHO: float = 0.50
SCOPE_MIN_SHARED_QUARTETS: int = 5
SCOPE_ALL_LINEAGE_Z_MARGIN: float = 0.15

ZQ_SD_TOL: float = 1e-8
ZQ_MEAN_TOL: float = 1e-12
TIE_TOL: float = 1e-12

SCOPE_STATUS_BOUND = "BOUND"
SCOPE_STATUS_DISCARDED = "DISCARDED_NO_VALID_SCOPE"


# ---------------------------------------------------------------------------
# Core mathematical primitives (directly unit-testable in Test 12)
# ---------------------------------------------------------------------------

def unscale_nmf_factor_to_expr(
    h_scaled: np.ndarray,
    sigma_f: np.ndarray,
    *,
    l1_normalize: bool = True,
) -> np.ndarray:
    """Unscale a scaled-space NMF loading vector back to original `log1p_cp10k` coordinates.

    Exact Part 03 §3 item 4 formula:
      h_{f,r,g}^{expr} = h_{f,r,g}^{scaled} * sigma_{f,g}
      w_{f,r} = h_{f,r}^{expr} / ||h_{f,r}^{expr}||_1
    """
    h = np.asarray(h_scaled, dtype=np.float64)
    sig = np.asarray(sigma_f, dtype=np.float64)
    if h.shape != sig.shape:
        raise ValueError(f"Shape mismatch between h_scaled {h.shape} and sigma_f {sig.shape}")
    if np.any(sig <= 0.0) or not np.all(np.isfinite(sig)):
        raise ValueError("sigma_f must be strictly positive finite values")

    h_expr = np.maximum(h, 0.0) * sig
    if not l1_normalize:
        return h_expr
    l1 = float(np.sum(np.abs(h_expr)))
    if l1 <= 1e-15:
        return np.zeros_like(h_expr)
    return h_expr / l1


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D non-negative/real vectors."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    val = float(np.dot(va, vb) / (na * nb))
    return float(np.clip(val, -1.0, 1.0))


def compute_z_q(u_values: Sequence[float] | np.ndarray) -> float:
    """Exact zero-variance-safe Z_Q formula (Master Specification §2.1.2).

    Given u_i = D_{T,i} - |D_{N,i}| for i in S:
      - If |S| < 2: returns NaN.
      - If sd(u, ddof=1) > 1e-8: returns mean(u) / sd(u, ddof=1).
      - Else if |mean(u)| <= 1e-12: returns 0.0  (so Z_Q(0, 0) == 0.0).
      - Else: returns +inf * sign(mean(u)).
    """
    arr = np.asarray(u_values, dtype=np.float64).ravel()
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return float("nan")
    mean_u = float(np.mean(arr))
    sd_u = float(np.std(arr, ddof=1))
    if sd_u > ZQ_SD_TOL:
        return mean_u / sd_u
    if abs(mean_u) <= ZQ_MEAN_TOL:
        return 0.0
    return math.copysign(math.inf, mean_u)


def deterministic_cosine_kmedoids(
    dist_matrix: np.ndarray,
    n_clusters: int,
    *,
    random_state: int,
    n_init: int = 5,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Pure-NumPy bit-deterministic PAM K-Medoids on a precomputed cosine distance matrix.

    Accepts a 32-bit unsigned integer `random_state` from `derive_seed32("kmedoids", ...)`
    so zero external package fragility or non-determinism can occur.
    Returns `(medoid_indices, labels, total_cost)`.
    """
    seed = int(random_state)
    if not (0 <= seed <= SEED32_MAX):
        raise ValueError(f"kmedoids random_state must be in [0, 2**32-1], got {seed}")

    D = np.asarray(dist_matrix, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"dist_matrix must be square 2D, got {D.shape}")
    n = int(D.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0.0

    k = max(1, min(int(n_clusters), n))
    if k == n:
        return np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64), 0.0

    rng = np.random.Generator(np.random.PCG64(seed))

    best_medoids: Optional[np.ndarray] = None
    best_labels: Optional[np.ndarray] = None
    best_cost = math.inf
    best_key: Optional[Tuple[float, Tuple[int, ...]]] = None

    for _init_idx in range(max(1, int(n_init))):
        # Deterministic K-Medoids++ initialization
        medoids_list: list[int] = [int(rng.integers(0, n))]
        for _ in range(1, k):
            d_min = np.min(D[:, medoids_list], axis=1)
            d_min[medoids_list] = 0.0
            probs = np.maximum(d_min, 0.0) ** 2
            p_sum = float(np.sum(probs))
            if p_sum <= 1e-15:
                remaining = [i for i in range(n) if i not in medoids_list]
                nxt = int(remaining[int(rng.integers(0, len(remaining)))])
            else:
                probs = probs / p_sum
                cdf = np.cumsum(probs)
                u = float(rng.random())
                nxt = int(np.searchsorted(cdf, u, side="right"))
                nxt = min(nxt, n - 1)
                if nxt in medoids_list:
                    remaining = [i for i in range(n) if i not in medoids_list]
                    nxt = remaining[0]
            medoids_list.append(nxt)

        medoids = np.asarray(sorted(medoids_list), dtype=np.int64)

        # Alternate assignment and within-cluster medoid update
        for _it in range(int(max_iter)):
            labels = np.argmin(D[:, medoids], axis=1).astype(np.int64)
            new_medoids = medoids.copy()
            for c in range(k):
                members = np.flatnonzero(labels == c)
                if members.size == 0:
                    continue
                sub_D = D[np.ix_(members, members)]
                intra_sums = np.sum(sub_D, axis=1)
                # Deterministic tie-break: smallest member index
                best_local = int(np.argmin(intra_sums))
                new_medoids[c] = int(members[best_local])
            new_medoids = np.sort(new_medoids)
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids

        # Greedy PAM swap refinement (fast for N <= 200, K <= 10)
        labels = np.argmin(D[:, medoids], axis=1).astype(np.int64)
        cur_cost = float(np.sum(D[np.arange(n), medoids[labels]]))
        improved = True
        swap_steps = 0
        while improved and swap_steps < 25:
            improved = False
            swap_steps += 1
            med_set = set(int(m) for m in medoids)
            non_meds = [i for i in range(n) if i not in med_set]
            best_swap_cost = cur_cost - 1e-12
            best_swap_medoids: Optional[np.ndarray] = None
            for c_pos in range(k):
                for cand in non_meds:
                    trial = medoids.copy()
                    trial[c_pos] = cand
                    t_dist = np.min(D[:, trial], axis=1)
                    t_cost = float(np.sum(t_dist))
                    if t_cost < best_swap_cost:
                        best_swap_cost = t_cost
                        best_swap_medoids = np.sort(trial)
            if best_swap_medoids is not None:
                medoids = best_swap_medoids
                labels = np.argmin(D[:, medoids], axis=1).astype(np.int64)
                cur_cost = best_swap_cost
                improved = True

        # Canonical cluster ordering by ascending medoid index
        medoids = np.sort(medoids)
        labels = np.argmin(D[:, medoids], axis=1).astype(np.int64)
        cur_cost = float(np.sum(D[np.arange(n), medoids[labels]]))
        key = (round(cur_cost, 12), tuple(int(m) for m in medoids))
        if best_key is None or key < best_key:
            best_key = key
            best_cost = cur_cost
            best_medoids = medoids.copy()
            best_labels = labels.copy()

    assert best_medoids is not None and best_labels is not None
    return best_medoids, best_labels, float(best_cost)


def compute_cluster_cosine_silhouettes(
    dist_matrix: np.ndarray,
    labels: np.ndarray,
) -> Dict[int, float]:
    """Compute exact per-cluster mean silhouette score on a precomputed cosine distance matrix."""
    D = np.asarray(dist_matrix, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64).ravel()
    uniq = sorted(set(int(x) for x in lbl.tolist()))
    if len(uniq) <= 1:
        return {c: 0.0 for c in uniq}

    members_by_c = {c: np.flatnonzero(lbl == c) for c in uniq}
    cluster_sil: Dict[int, float] = {}

    for c in uniq:
        idx_c = members_by_c[c]
        m = int(idx_c.size)
        if m <= 1:
            cluster_sil[c] = 0.0
            continue
        # Mean intra-cluster distance a(i) excluding self
        a_vals = np.sum(D[np.ix_(idx_c, idx_c)], axis=1) / float(m - 1)
        # Min mean inter-cluster distance b(i)
        b_vals = np.full(m, math.inf, dtype=np.float64)
        for c_other in uniq:
            if c_other == c:
                continue
            idx_o = members_by_c[c_other]
            if idx_o.size == 0:
                continue
            mean_other = np.mean(D[np.ix_(idx_c, idx_o)], axis=1)
            b_vals = np.minimum(b_vals, mean_other)
        denom = np.maximum(a_vals, b_vals)
        s_vals = np.where(denom > 1e-15, (b_vals - a_vals) / denom, 0.0)
        cluster_sil[c] = float(np.mean(s_vals))

    return cluster_sil


# ---------------------------------------------------------------------------
# Fold-level NMF consensus & cross-fold Hungarian synthesis
# ---------------------------------------------------------------------------

@dataclass
class FoldNMFConsensusResult:
    """Within-fold NMF consensus output for one outer training fold D_{-f}."""

    lineage: str
    fold_id: int
    n_sampled_cells: int
    n_donors_in_fold: int
    hvg_genes: Tuple[str, ...]
    sigma_f: np.ndarray  # (n_hvg,) float64
    n_raw_components: int
    n_after_outlier_filter: int
    n_clusters_retained: int
    cluster_silhouettes: Tuple[float, ...]
    scaled_consensus_factors: np.ndarray  # (n_retained, n_hvg) float64
    expr_unscaled_weights_hvg: np.ndarray  # (n_retained, n_hvg) float64 L1-normalized
    expr_unscaled_weights_gate: np.ndarray  # (n_retained, |G_gate|) float64 embedded in G_gate


@dataclass
class DiscoveredStableProgram:
    """Cross-fold stable expression program P_r (top-30 genes, disjoint from gate genes)."""

    program_id: str
    lineage: str
    ref_fold_factor_idx: int
    matched_fold_indices: Dict[int, int]
    cross_fold_cosines: Dict[int, float]
    min_cross_fold_cosine: float
    top_genes: Tuple[str, ...]  # exact 30 genes (or min(30, n_nonzero))
    top_gene_weights: Dict[str, float]  # L1-renormalized over top_genes (sum == 1.0)
    full_gate_weights: np.ndarray  # (|G_gate|,) float64 5-fold mean w_bar_r (for M7 GSEA)


def sample_fold_cells_balanced(
    fold_bags: Sequence[BagExpressionInput],
    gate_axis_genes: Sequence[str],
    *,
    lineage: str,
    fold_id: int,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    max_cells_per_donor_tissue: int = NMF_MAX_CELLS_PER_DONOR_TISSUE,
    scale_factor: float = 10000.0,
) -> Tuple[sp.csr_matrix, Tuple[str, ...], np.ndarray]:
    """Sample up to 500 pure lineage cells per `(donor, tissue)` in fold D_{-f} on `G_gate`.

    Excludes `MT-*`, `RPS*/RPL*`, `HBA*/HBB*`, V(D)J variable segments, and `lineage`
    gate-exclusion genes (`Part 03 §2.2 & §3`).
    Returns `(X_cand_csr, candidate_genes, cell_donor_uids)`.
    """
    if not fold_bags:
        raise ValueError(f"Empty fold_bags for lineage={lineage!r}, fold={fold_id}")

    gate_excl = get_gate_exclusion_genes(lineage, subpop_cfg=subpop_cfg)
    unique_gate = list(dict.fromkeys(str(g) for g in gate_axis_genes))

    # Intersect measured & present genes across all training bags of this fold inside G_gate
    common_measured: Optional[set[str]] = None
    for bag in fold_bags:
        lib_meas = set(bag.measured_genes) & set(str(g) for g in bag.genes)
        if common_measured is None:
            common_measured = lib_meas
        else:
            common_measured &= lib_meas
    assert common_measured is not None

    candidate_genes = tuple(
        g
        for g in sorted(set(unique_gate) & common_measured)
        if (not is_excluded_train_axis_gene(g)) and (g not in gate_excl)
    )
    if not candidate_genes:
        raise ValueError(
            f"Zero NMF candidate genes left after exclusions for lineage={lineage!r}, fold={fold_id}"
        )

    # Group bags deterministically by (donor_uid, tissue_type)
    by_dt: Dict[Tuple[str, str], List[BagExpressionInput]] = {}
    for bag in sorted(fold_bags, key=lambda b: (b.donor_uid, b.tissue_type, b.library_uid)):
        if bag.n_cells > 0:
            by_dt.setdefault((bag.donor_uid, bag.tissue_type), []).append(bag)

    # Pre-normalize each bag on G_gate once and slice candidate_genes columns
    cand_set = set(candidate_genes)
    cand_pos = {g: i for i, g in enumerate(candidate_genes)}
    n_cand = len(candidate_genes)

    blocks: List[sp.csr_matrix] = []
    donor_labels: List[str] = []

    for (donor_i, tissue_t) in sorted(by_dt.keys()):
        dt_bags = by_dt[(donor_i, tissue_t)]
        total_cells = sum(b.n_cells for b in dt_bags)
        if total_cells == 0:
            continue

        if total_cells <= int(max_cells_per_donor_tissue):
            chosen_global = np.arange(total_cells, dtype=np.int64)
        else:
            rng = make_numpy_rng("nmf_sub", lineage, fold_id, donor_i, tissue_t)
            chosen_global = np.sort(
                rng.choice(total_cells, size=int(max_cells_per_donor_tissue), replace=False)
            ).astype(np.int64)

        # Map chosen global indices back to per-bag local rows
        offset = 0
        for bag in dt_bags:
            n_b = bag.n_cells
            in_bag = chosen_global[(chosen_global >= offset) & (chosen_global < offset + n_b)] - offset
            offset += n_b
            if in_bag.size == 0:
                continue

            x_gate, obs_genes, _ = normalize_bag_on_gene_axis(
                bag,
                unique_gate,
                scale_factor=scale_factor,
            )
            obs_g2i = {g: i for i, g in enumerate(obs_genes)}
            cand_cols = np.asarray([obs_g2i[g] for g in candidate_genes], dtype=np.int64)
            sub_x = x_gate[in_bag, :][:, cand_cols].tocsr()
            blocks.append(sub_x)
            donor_labels.extend([donor_i] * int(in_bag.size))

    if not blocks:
        empty = sp.csr_matrix((0, n_cand), dtype=np.float64)
        return empty, candidate_genes, np.zeros(0, dtype=object)

    X_cand = sp.vstack(blocks, format="csr").astype(np.float64)
    return X_cand, candidate_genes, np.asarray(donor_labels, dtype=object)


def select_donor_equal_weight_hvgs(
    X_cand: sp.csr_matrix | np.ndarray,
    candidate_genes: Sequence[str],
    cell_donor_uids: Sequence[str] | np.ndarray,
    *,
    n_hvg: int = NMF_N_HVG,
) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Select top `n_hvg` donor-equal-weight HVGs (deterministic tie-break by gene name).

    Each donor gets equal total weight `1 / n_donors`, distributed equally among that donor's cells.
    Returns `(selected_hvg_genes, selected_col_indices)`.
    """
    n_cells, n_genes = int(X_cand.shape[0]), int(X_cand.shape[1])
    if n_cells == 0 or n_genes == 0:
        raise ValueError("Cannot select HVGs from empty matrix")

    donors = np.asarray(cell_donor_uids, dtype=object)
    uniq_donors, counts = np.unique(donors, return_counts=True)
    n_donors = float(len(uniq_donors))
    count_map = {str(d): float(c) for d, c in zip(uniq_donors, counts)}
    weights = np.asarray([1.0 / (n_donors * count_map[str(d)]) for d in donors], dtype=np.float64)

    if sp.issparse(X_cand):
        X_csr = X_cand.tocsr().astype(np.float64, copy=False)
        mean_g = np.asarray(weights @ X_csr, dtype=np.float64).ravel()
        X_sq = X_csr.copy()
        X_sq.data = X_sq.data ** 2
        mean_sq_g = np.asarray(weights @ X_sq, dtype=np.float64).ravel()
    else:
        X_arr = np.asarray(X_cand, dtype=np.float64)
        mean_g = weights @ X_arr
        mean_sq_g = weights @ (X_arr ** 2)

    var_g = np.maximum(mean_sq_g - mean_g ** 2, 0.0)
    k = min(int(n_hvg), n_genes)
    # Deterministic ranking: variance descending, gene name ascending
    order = sorted(range(n_genes), key=lambda idx: (-float(var_g[idx]), str(candidate_genes[idx])))
    sel_idx = np.asarray(order[:k], dtype=np.int64)
    sel_genes = tuple(str(candidate_genes[i]) for i in sel_idx.tolist())
    return sel_genes, sel_idx


def _compute_col_std(X: sp.csr_matrix | np.ndarray, *, floor: float = NMF_SIGMA_FLOOR) -> np.ndarray:
    """Compute per-gene standard deviation `sigma_{f,g} = max(sd_c(x_{cg}), floor)`."""
    n_cells = int(X.shape[0])
    if n_cells == 0:
        return np.full(X.shape[1], float(floor), dtype=np.float64)
    if sp.issparse(X):
        X_csr = X.tocsr().astype(np.float64, copy=False)
        mean_g = np.asarray(X_csr.sum(axis=0), dtype=np.float64).ravel() / float(n_cells)
        X_sq = X_csr.copy()
        X_sq.data = X_sq.data ** 2
        mean_sq_g = np.asarray(X_sq.sum(axis=0), dtype=np.float64).ravel() / float(n_cells)
        var_g = np.maximum(mean_sq_g - mean_g ** 2, 0.0)
        sd_g = np.sqrt(var_g)
    else:
        sd_g = np.std(np.asarray(X, dtype=np.float64), axis=0, ddof=0)
    return np.maximum(sd_g, float(floor))


def _fit_nmf_restart(X_scaled, lineage, fold_id, run, n_components, max_iter, tol):
    if isinstance(X_scaled, Path):
        # SciPy can canonicalize sparse indices during NMF input validation.
        X_scaled = load(X_scaled, mmap_mode="c")
    with threadpool_limits(limits=1):
        model = NMF(
            n_components=n_components,
            init="random",
            random_state=derive_seed32("nmf_run", lineage, fold_id, run),
            solver="cd",
            beta_loss="frobenius",
            max_iter=int(max_iter),
            tol=float(tol),
        )
        model.fit(X_scaled)
        H = np.asarray(model.components_, dtype=np.float64)
        norms = np.linalg.norm(H, axis=1)
        return [H[i] / norms[i] for i in range(H.shape[0]) if norms[i] > 1e-12]


def run_within_fold_consensus_nmf(
    X_hvg: sp.csr_matrix | np.ndarray,
    hvg_genes: Sequence[str],
    gate_axis_genes: Sequence[str],
    *,
    lineage: str,
    fold_id: int,
    n_donors_in_fold: int,
    n_components: int = NMF_N_COMPONENTS,
    n_restarts: int = NMF_N_RESTARTS,
    max_iter: int = NMF_MAX_ITER,
    tol: float = NMF_TOL,
    sigma_floor: float = NMF_SIGMA_FLOOR,
    outlier_cosine_dist_max: float = NMF_OUTLIER_COSINE_DIST_MAX,
    min_within_fold_silhouette: float = NMF_MIN_WITHIN_FOLD_SILHOUETTE,
    n_workers: int = 1,
    executor: Optional[ProcessPoolExecutor] = None,
) -> FoldNMFConsensusResult:
    """Execute 20-restart seed32 NMF, outlier filter, cosine K-Medoids, and sigma_f unscaling for one fold."""
    n_cells, n_hvg = int(X_hvg.shape[0]), int(X_hvg.shape[1])
    unique_gate = list(dict.fromkeys(str(g) for g in gate_axis_genes))
    n_gate = len(unique_gate)
    gate_pos = {g: i for i, g in enumerate(unique_gate)}

    sigma_f = _compute_col_std(X_hvg, floor=sigma_floor)
    inv_sigma = 1.0 / sigma_f
    if sp.issparse(X_hvg):
        X_scaled = (X_hvg.tocsr().astype(np.float64, copy=False) @ sp.diags(inv_sigma)).tocsr()
    else:
        X_scaled = np.asarray(X_hvg, dtype=np.float64) * inv_sigma[np.newaxis, :]

    k_nmf = max(1, min(int(n_components), n_cells, n_hvg))
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    runs = range(1, int(n_restarts) + 1)

    def run_parallel(pool):
        with TemporaryDirectory(prefix="crlm-nmf-") as tmp:
            matrix_path = Path(tmp) / "fold.joblib"
            dump(X_scaled, matrix_path)
            futures = [pool.submit(_fit_nmf_restart, matrix_path, lineage, fold_id, run,
                                   k_nmf, max_iter, tol) for run in runs]
            # Keep the shared matrix alive until every submitted task is done.
            wait(futures)
            return [row for future in futures for row in future.result()]

    if executor is not None:
        pooled_rows = run_parallel(executor)
    elif n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            pooled_rows = run_parallel(pool)
    else:
        pooled_rows = [row for run in runs for row in _fit_nmf_restart(
            X_scaled, lineage, fold_id, run, k_nmf, max_iter, tol
        )]

    n_raw = len(pooled_rows)
    if n_raw < max(2, k_nmf):
        return FoldNMFConsensusResult(
            lineage=lineage,
            fold_id=int(fold_id),
            n_sampled_cells=n_cells,
            n_donors_in_fold=int(n_donors_in_fold),
            hvg_genes=tuple(str(g) for g in hvg_genes),
            sigma_f=sigma_f,
            n_raw_components=n_raw,
            n_after_outlier_filter=n_raw,
            n_clusters_retained=0,
            cluster_silhouettes=(),
            scaled_consensus_factors=np.zeros((0, n_hvg), dtype=np.float64),
            expr_unscaled_weights_hvg=np.zeros((0, n_hvg), dtype=np.float64),
            expr_unscaled_weights_gate=np.zeros((0, n_gate), dtype=np.float64),
        )

    H_pool = np.vstack(pooled_rows)  # (n_raw, n_hvg), L2-normalized rows
    D_full = np.clip(1.0 - (H_pool @ H_pool.T), 0.0, 2.0)
    np.fill_diagonal(D_full, 0.0)

    # Neighbor-outlier filter (cNMF 30% nearest-neighbor density filter)
    k_nn = min(max(1, int(math.floor(0.30 * float(n_restarts)))), n_raw - 1)
    sorted_d = np.sort(D_full, axis=1)
    nn_mean_dist = np.mean(sorted_d[:, 1 : 1 + k_nn], axis=1)
    keep_idx = np.flatnonzero(nn_mean_dist <= float(outlier_cosine_dist_max))
    if keep_idx.size < max(2, k_nmf):
        # NEVER reinstate outlier-rejected factors: return 0 stable clusters cleanly
        return FoldNMFConsensusResult(
            lineage=lineage,
            fold_id=int(fold_id),
            n_sampled_cells=n_cells,
            n_donors_in_fold=int(n_donors_in_fold),
            hvg_genes=tuple(str(g) for g in hvg_genes),
            sigma_f=sigma_f,
            n_raw_components=n_raw,
            n_after_outlier_filter=int(keep_idx.size),
            n_clusters_retained=0,
            cluster_silhouettes=(),
            scaled_consensus_factors=np.zeros((0, n_hvg), dtype=np.float64),
            expr_unscaled_weights_hvg=np.zeros((0, n_hvg), dtype=np.float64),
            expr_unscaled_weights_gate=np.zeros((0, n_gate), dtype=np.float64),
        )

    H_filt = H_pool[keep_idx]
    D_filt = D_full[np.ix_(keep_idx, keep_idx)]
    n_filt = int(H_filt.shape[0])

    k_clusters = min(k_nmf, n_filt)
    kmed_seed = derive_seed32("kmedoids", lineage, fold_id)
    medoids, labels, _cost = deterministic_cosine_kmedoids(
        D_filt,
        n_clusters=k_clusters,
        random_state=kmed_seed,
    )
    sil_map = compute_cluster_cosine_silhouettes(D_filt, labels)

    retained_scaled: List[np.ndarray] = []
    retained_expr_hvg: List[np.ndarray] = []
    retained_expr_gate: List[np.ndarray] = []
    retained_sils: List[float] = []

    missing_hvg_gate = [str(g) for g in hvg_genes if str(g) not in gate_pos]
    if missing_hvg_gate:
        raise ValueError(f"HVG gene(s) not present in gate_axis_genes: {missing_hvg_gate[:10]}")
    hvg_gate_cols = np.asarray([gate_pos[str(g)] for g in hvg_genes], dtype=np.int64)

    for c_idx in range(len(medoids)):
        members = np.flatnonzero(labels == c_idx)
        sil = float(sil_map.get(c_idx, 0.0))
        if members.size < 2 or sil < float(min_within_fold_silhouette):
            continue
        # Consensus factor in scaled space: elementwise median of cluster L2-normalized vectors
        h_scaled = np.median(H_filt[members], axis=0)
        if float(np.sum(np.abs(h_scaled))) <= 1e-12:
            h_scaled = H_filt[int(medoids[c_idx])].copy()

        # CRITICAL Part 03 §3 item 4: multiply back by fold sigma_f and L1-normalize BEFORE cross-fold alignment!
        w_hvg = unscale_nmf_factor_to_expr(h_scaled, sigma_f, l1_normalize=True)
        if float(np.sum(np.abs(w_hvg))) <= 1e-12:
            continue

        w_gate = np.zeros(n_gate, dtype=np.float64)
        w_gate[hvg_gate_cols] = w_hvg

        retained_scaled.append(h_scaled)
        retained_expr_hvg.append(w_hvg)
        retained_expr_gate.append(w_gate)
        retained_sils.append(sil)

    if retained_scaled:
        sc_arr = np.vstack(retained_scaled)
        eh_arr = np.vstack(retained_expr_hvg)
        eg_arr = np.vstack(retained_expr_gate)
    else:
        sc_arr = np.zeros((0, n_hvg), dtype=np.float64)
        eh_arr = np.zeros((0, n_hvg), dtype=np.float64)
        eg_arr = np.zeros((0, n_gate), dtype=np.float64)

    return FoldNMFConsensusResult(
        lineage=lineage,
        fold_id=int(fold_id),
        n_sampled_cells=n_cells,
        n_donors_in_fold=int(n_donors_in_fold),
        hvg_genes=tuple(str(g) for g in hvg_genes),
        sigma_f=sigma_f,
        n_raw_components=n_raw,
        n_after_outlier_filter=n_filt,
        n_clusters_retained=len(retained_scaled),
        cluster_silhouettes=tuple(retained_sils),
        scaled_consensus_factors=sc_arr,
        expr_unscaled_weights_hvg=eh_arr,
        expr_unscaled_weights_gate=eg_arr,
    )


def align_and_synthesize_cross_fold_programs(
    fold_results: Sequence[FoldNMFConsensusResult],
    gate_axis_genes: Sequence[str],
    *,
    lineage: str,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    expected_n_folds: int = 5,
    min_cross_fold_cosine: float = NMF_MIN_CROSS_FOLD_COSINE,
    top_n_genes: int = NMF_TOP_GENES,
) -> List[DiscoveredStableProgram]:
    """Hungarian max-cosine align unscaled `w_{f,r}` across exact 5 folds to Fold 1 and synthesize top-30 programs.

    Enforces:
    - Exact `expected_n_folds` (5/5) distinct folds (NEVER accepts singleton/partial folds!).
    - All 5/5 folds matched with `min_{f=2..5} cos(w_{1,r}, w_{f,pi_f(r)}) >= 0.75`.
    - Exact `top_n_genes` (30) strictly positive non-excluded core genes (drops degenerate factors with < 30!).
    - Strict disjointness from `lineage` gate-exclusion genes and excluded train-axis genes!
    """
    if int(expected_n_folds) != 5:
        raise ValueError(f"Canonical JointDev_5Fold cross-fold alignment requires expected_n_folds == 5, got {expected_n_folds}")
    ordered_folds = sorted(fold_results, key=lambda r: int(r.fold_id))
    distinct_fold_ids = {int(r.fold_id) for r in ordered_folds}
    if len(ordered_folds) != int(expected_n_folds) or len(distinct_fold_ids) != int(expected_n_folds):
        raise ValueError(
            f"Cross-fold alignment requires exact {expected_n_folds} distinct folds, "
            f"got {len(ordered_folds)} folds (distinct ids={sorted(distinct_fold_ids)})."
        )
    ref = ordered_folds[0]
    n_ref = int(ref.expr_unscaled_weights_gate.shape[0])
    if n_ref == 0:
        return []

    unique_gate = tuple(dict.fromkeys(str(g) for g in gate_axis_genes))
    gate_excl = get_gate_exclusion_genes(lineage, subpop_cfg=subpop_cfg)

    # Hungarian max-cosine matching of each non-reference fold against Fold 1 (ref)
    fold_match_map: Dict[int, Dict[int, Tuple[int, float]]] = {}
    for other in ordered_folds[1:]:
        n_oth = int(other.expr_unscaled_weights_gate.shape[0])
        if n_oth == 0:
            return []
        W_ref = ref.expr_unscaled_weights_gate
        W_oth = other.expr_unscaled_weights_gate
        ref_norms = np.maximum(np.linalg.norm(W_ref, axis=1, keepdims=True), 1e-15)
        oth_norms = np.maximum(np.linalg.norm(W_oth, axis=1, keepdims=True), 1e-15)
        cos_mat = np.clip((W_ref / ref_norms) @ (W_oth / oth_norms).T, 0.0, 1.0)
        row_ind, col_ind = linear_sum_assignment(-cos_mat)
        fold_match_map[int(other.fold_id)] = {
            int(r): (int(c), float(cos_mat[r, c])) for r, c in zip(row_ind, col_ind)
        }

    raw_programs: List[Tuple[float, Tuple[str, ...], Dict[str, Any]]] = []
    for r_idx in range(n_ref):
        matched_indices: Dict[int, int] = {int(ref.fold_id): r_idx}
        cos_by_fold: Dict[int, float] = {}
        ok_all = True
        for other in ordered_folds[1:]:
            fid = int(other.fold_id)
            match_pair = fold_match_map[fid].get(r_idx)
            if match_pair is None:
                ok_all = False
                break
            c_idx, cos_val = match_pair
            if cos_val < float(min_cross_fold_cosine):
                ok_all = False
                break
            matched_indices[fid] = c_idx
            cos_by_fold[fid] = cos_val

        if not ok_all or not cos_by_fold:
            continue

        min_cos = min(cos_by_fold.values())
        aligned_vecs = [
            f_res.expr_unscaled_weights_gate[matched_indices[int(f_res.fold_id)]]
            for f_res in ordered_folds
        ]
        w_bar = np.mean(np.vstack(aligned_vecs), axis=0)

        # Zero out any excluded genes defensively and require >= top_n_genes strictly positive core genes
        valid_gene_indices = [
            idx
            for idx, g in enumerate(unique_gate)
            if (g not in gate_excl) and (not is_excluded_train_axis_gene(g)) and float(w_bar[idx]) > 0.0
        ]
        if len(valid_gene_indices) < int(top_n_genes):
            # Drop degenerate factor with fewer than 30 strictly positive core genes (preserves exact frozen denom!)
            continue

        # Sort descending by 5-fold mean weight, tie-break lexicographically by gene name
        valid_gene_indices.sort(key=lambda idx: (-float(w_bar[idx]), unique_gate[idx]))
        top_idx = valid_gene_indices[: int(top_n_genes)]
        top_genes = tuple(unique_gate[i] for i in top_idx)
        assert len(top_genes) == int(top_n_genes)

        # Hard invariant assertion: P_r MUST be strictly disjoint from lineage gate-exclusion genes
        overlap = set(top_genes) & gate_excl
        assert not overlap, f"Program {lineage} leaked gate-exclusion genes: {sorted(overlap)}"

        raw_top_w = np.asarray([float(w_bar[i]) for i in top_idx], dtype=np.float64)
        w_sum = float(np.sum(raw_top_w))
        if w_sum <= 1e-15:
            continue
        renorm_w = raw_top_w / w_sum
        top_weights = {g: float(w) for g, w in zip(top_genes, renorm_w)}

        raw_programs.append(
            (
                -float(min_cos),
                top_genes,
                {
                    "ref_fold_factor_idx": r_idx,
                    "matched_fold_indices": matched_indices,
                    "cross_fold_cosines": cos_by_fold,
                    "min_cross_fold_cosine": float(min_cos),
                    "top_genes": top_genes,
                    "top_gene_weights": top_weights,
                    "full_gate_weights": w_bar,
                },
            )
        )

    # Deterministic program ordering and canonical IDs
    raw_programs.sort(key=lambda item: (item[0], item[1]))
    programs: List[DiscoveredStableProgram] = []
    for idx, (_neg_cos, _genes, info) in enumerate(raw_programs, start=1):
        programs.append(
            DiscoveredStableProgram(
                program_id=f"{lineage}_P{idx:02d}",
                lineage=lineage,
                ref_fold_factor_idx=info["ref_fold_factor_idx"],
                matched_fold_indices=info["matched_fold_indices"],
                cross_fold_cosines=info["cross_fold_cosines"],
                min_cross_fold_cosine=info["min_cross_fold_cosine"],
                top_genes=info["top_genes"],
                top_gene_weights=info["top_gene_weights"],
                full_gate_weights=info["full_gate_weights"],
            )
        )
    return programs


def discover_consensus_nmf_programs_for_lineage(
    lineage_bags: Sequence[BagExpressionInput],
    outer_folds: Sequence[Mapping[str, Any]],
    gate_axis_genes: Sequence[str],
    *,
    lineage: str,
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    max_cells_per_donor_tissue: int = NMF_MAX_CELLS_PER_DONOR_TISSUE,
    n_hvg: int = NMF_N_HVG,
    n_components: int = NMF_N_COMPONENTS,
    n_restarts: int = NMF_N_RESTARTS,
    max_iter: int = NMF_MAX_ITER,
    tol: float = NMF_TOL,
    outlier_cosine_dist_max: float = NMF_OUTLIER_COSINE_DIST_MAX,
    min_within_fold_silhouette: float = NMF_MIN_WITHIN_FOLD_SILHOUETTE,
    min_cross_fold_cosine: float = NMF_MIN_CROSS_FOLD_COSINE,
    top_n_genes: int = NMF_TOP_GENES,
    expected_n_folds: int = 5,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[List[DiscoveredStableProgram], List[FoldNMFConsensusResult]]:
    """Run full 5-fold outer-training-set consensus NMF discovery for one canonical lineage.

    Per Part 03 §3 item 1: pools ALL pure lineage cells (`n_cells > 0`, including pure cells from
    `<50`-cell libraries) per `(donor, tissue)` before the 500-cell balanced subsampling cap
    (the `>= 50` pure-cell cutoff applies only to bag-level scoring, not NMF cell pooling!).
    """
    pure_cell_bags = [b for b in lineage_bags if b.lineage == lineage and b.n_cells > 0]
    if len(outer_folds) != int(expected_n_folds):
        raise ValueError(
            f"Expected exact {expected_n_folds} outer_folds for lineage={lineage!r}, got {len(outer_folds)}"
        )
    seen_test_donors: set[str] = set()
    for ofold in outer_folds:
        tr_set = set(str(d) for d in ofold["train_donors"])
        te_set = set(str(d) for d in ofold.get("test_donors", []))
        if tr_set & te_set:
            raise ValueError(f"Outer fold {ofold['outer_fold']} leaks test donors into train_donors: {sorted(tr_set & te_set)}")
        if seen_test_donors & te_set:
            raise ValueError(f"Outer fold {ofold['outer_fold']} repeats test donors across folds: {sorted(seen_test_donors & te_set)}")
        seen_test_donors |= te_set

    fold_results: List[FoldNMFConsensusResult] = []

    for ofold in sorted(outer_folds, key=lambda f: int(f["outer_fold"])):
        fid = int(ofold["outer_fold"])
        train_donors = set(str(d) for d in ofold["train_donors"])
        f_bags = [b for b in pure_cell_bags if b.donor_uid in train_donors]
        if not f_bags:
            raise ValueError(f"Zero pure-cell training bags in outer fold {fid} for lineage {lineage!r}")

        X_cand, cand_genes, cell_donors = sample_fold_cells_balanced(
            f_bags,
            gate_axis_genes,
            lineage=lineage,
            fold_id=fid,
            subpop_cfg=subpop_cfg,
            max_cells_per_donor_tissue=max_cells_per_donor_tissue,
        )
        hvg_genes, hvg_cols = select_donor_equal_weight_hvgs(
            X_cand,
            cand_genes,
            cell_donors,
            n_hvg=n_hvg,
        )
        X_hvg = X_cand[:, hvg_cols].tocsr()
        n_donors_present = len(set(str(d) for d in cell_donors.tolist()))

        f_res = run_within_fold_consensus_nmf(
            X_hvg,
            hvg_genes,
            gate_axis_genes,
            lineage=lineage,
            fold_id=fid,
            n_donors_in_fold=n_donors_present,
            n_components=n_components,
            n_restarts=n_restarts,
            max_iter=max_iter,
            tol=tol,
            outlier_cosine_dist_max=outlier_cosine_dist_max,
            min_within_fold_silhouette=min_within_fold_silhouette,
            executor=executor,
        )
        fold_results.append(f_res)

    programs = align_and_synthesize_cross_fold_programs(
        fold_results,
        gate_axis_genes,
        lineage=lineage,
        subpop_cfg=subpop_cfg,
        expected_n_folds=expected_n_folds,
        min_cross_fold_cosine=min_cross_fold_cosine,
        top_n_genes=top_n_genes,
    )
    return programs, fold_results


# ---------------------------------------------------------------------------
# Dev Scope Eligibility Evaluation & Branches A / B / C1 / C2 Scope Binding
# ---------------------------------------------------------------------------

@dataclass
class ScopeDevEvaluation:
    """Complete Dev-set eligibility metrics for one `(program_id, subpop_enum)` pair."""

    program_id: str
    lineage: str
    subpop_enum: str
    priority_rank: int
    is_valid: bool
    fail_reasons: Tuple[str, ...]
    direction: Optional[int]  # +1 | -1 | None
    dev_paired_mean_raw: float
    mean_245_raw: float
    mean_164_raw: float
    n_pairs_245: int
    n_pairs_164: int
    n_pairs_total: int
    n_nontie_pairs: int
    nontie_concordance: float
    quartet_donors: Tuple[str, ...]
    n_quartet_total: int
    n_quartet_164: int
    quartet_dt_by_donor: Dict[str, float]  # oriented by direction
    quartet_dn_by_donor: Dict[str, float]  # oriented by direction
    sum_dt_q: float
    sum_abs_dn_q: float
    bg_ratio_q: float
    z_q_own: float
    rho_depth: float
    rho_ribo: float
    rho_hsp: float
    lesion_scores: Tuple[ConfirmatoryLesionScore, ...] = ()


@dataclass(frozen=True)
class ScopeBindingResult:
    """Unique scope binding outcome for one stable program under Branches A / B / C1 / C2."""

    program_id: str
    lineage: str
    status: str  # BOUND | DISCARDED_NO_VALID_SCOPE
    branch: str  # A_NO_VALID_SCOPE | B_UNIQUE_VALID | C1_ALL_LINEAGE_PREFERRED | C1_TOTAL_ORDER | C2_STATIC_PRIORITY_FALLBACK
    bound_scope: Optional[str]
    direction: Optional[int]  # +1 | -1 | None
    valid_scopes: Tuple[str, ...]
    shared_quartet_donors: Tuple[str, ...]
    n_shared_quartets: int
    z_q_on_shared: Dict[str, float]
    mean_u_on_shared: Dict[str, float]
    bound_priority_rank: Optional[int]


def _safe_spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman correlation returning NaN whenever undefined (unmeasurable / <3 pairs / zero variance)."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size == 0 or ax.shape != ay.shape:
        return float("nan")
    if not (np.all(np.isfinite(ax)) and np.all(np.isfinite(ay))):
        return float("nan")
    if ax.size < 3:
        return float("nan")
    if float(np.std(ax)) <= 1e-12 or float(np.std(ay)) <= 1e-12:
        return float("nan")
    res = spearmanr(ax, ay)
    rho = float(res.statistic)
    return float("nan") if not math.isfinite(rho) else rho


def _compute_bag_subpop_confounders(
    bag: BagExpressionInput,
    cell_indices: np.ndarray,
    gate_axis_genes: Sequence[str],
    *,
    scale_factor: float = 10000.0,
) -> Tuple[float, float, float]:
    """Compute `(mean_depth_proxy, mean_ribo_expr, mean_hsp_expr)` on cells of a subpop.

    Depth proxy uses `log1p(n_genes_detected_in_G_gate)` so it is 100% symmetric between
    integer UMI (`GSE245552`) and continuous `linear_cp10k` (`GSE164522`) without fabricating log_UMI!
    """
    idx = np.asarray(cell_indices, dtype=np.int64).ravel()
    if idx.size == 0:
        return float("nan"), float("nan"), float("nan")

    lib_genes = [str(g) for g in bag.genes]
    g2i = {g: i for i, g in enumerate(lib_genes)}
    measured = bag.measured_genes
    gate_set = set(str(g) for g in gate_axis_genes)

    # Depth proxy: log1p(n_expressed_measured_gate_genes)
    gate_cols = np.asarray([g2i[g] for g in lib_genes if g in measured and g in gate_set], dtype=np.int64)
    sub_rows = bag.matrix[idx, :].tocsr()
    if gate_cols.size > 0:
        sub_gate = sub_rows[:, gate_cols]
        n_det = np.asarray((sub_gate > 0).sum(axis=1), dtype=np.float64).ravel()
        mean_depth = float(np.mean(np.log1p(n_det)))
    else:
        mean_depth = float("nan")

    # Normalize measured library genes to log1p_cp10k for ribo & HSP/stress mean expression
    obs_all_cols = np.asarray([g2i[g] for g in lib_genes if g in measured], dtype=np.int64)
    obs_all_names = [g for g in lib_genes if g in measured]
    if obs_all_cols.size == 0:
        return mean_depth, float("nan"), float("nan")

    sub_lin = sub_rows[:, obs_all_cols].astype(np.float64, copy=True).tocsr()
    sub_lin.eliminate_zeros()
    if bag.value_scale == "log1p_cp10k" and sub_lin.nnz > 0:
        np.expm1(sub_lin.data, out=sub_lin.data)
    row_sums = np.asarray(sub_lin.sum(axis=1), dtype=np.float64).ravel()
    inv_scale = np.zeros_like(row_sums)
    pos = row_sums > 0.0
    inv_scale[pos] = float(scale_factor) / row_sums[pos]
    if sub_lin.nnz > 0:
        sub_lin.data *= np.repeat(inv_scale, np.diff(sub_lin.indptr))
        np.log1p(sub_lin.data, out=sub_lin.data)

    ribo_local = np.asarray([i for i, g in enumerate(obs_all_names) if is_ribosomal_gene(g)], dtype=np.int64)
    hsp_local = np.asarray([i for i, g in enumerate(obs_all_names) if is_hsp_or_stress_gene(g)], dtype=np.int64)

    mean_ribo = float(sub_lin[:, ribo_local].mean()) if (ribo_local.size > 0 and np.any(pos)) else float("nan")
    mean_hsp = float(sub_lin[:, hsp_local].mean()) if (hsp_local.size > 0 and np.any(pos)) else float("nan")
    return mean_depth, mean_ribo, mean_hsp


def evaluate_program_scope_on_dev(
    *,
    program: DiscoveredStableProgram,
    subpop_enum: str,
    lineage_bags: Sequence[BagExpressionInput],
    subpop_evals_by_bag_key: Mapping[str, BagSubpopEvaluation],
    hk_reference_genes: Sequence[str],
    gate_axis_genes: Sequence[str],
    subpop_cfg: Optional[Mapping[str, Any]] = None,
    min_164_quartets: int = DEV_MIN_164_QUARTETS,
    min_nontie_concordance: float = DEV_MIN_NONTIE_CONCORDANCE,
    max_bg_ratio: float = DEV_MAX_BG_RATIO,
    max_confounder_abs_rho: float = DEV_MAX_CONFOUNDER_ABS_RHO,
) -> ScopeDevEvaluation:
    """Evaluate one `(program, subpop_enum)` against ALL 6 Dev eligibility criteria (Part 03 §3 item 5)."""
    p_rank = get_priority_rank(program.lineage, subpop_enum, subpop_cfg=subpop_cfg)
    lesion_scores: List[ConfirmatoryLesionScore] = []

    conf_by_lesion: Dict[Tuple[str, str, str], List[Tuple[float, float, float]]] = {}

    for bag_idx, bag in enumerate(sorted(lineage_bags, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.library_uid))):
        if not bag.is_eligible or bag.lineage != program.lineage:
            continue
        ev = subpop_evals_by_bag_key[bag.bag_key]
        sp_status = ev.gate_result.subpop_status[subpop_enum]
        sp_idx = ev.get_subpop_indices(subpop_enum)
        ls = score_confirmatory_program_lesion(
            matrix=bag.matrix,
            genes=bag.genes.tolist(),
            measured_genes=bag.measured_genes,
            value_scale=bag.value_scale,
            subpop_cell_indices=sp_idx,
            n_lineage_cells=bag.n_cells,
            program_weights=program.top_gene_weights,
            hk_reference_genes=hk_reference_genes,
            subpop_status=sp_status,
            library_uid=bag.library_uid,
            cohort_id=bag.cohort_id,
            donor_uid=bag.donor_uid,
            tissue_type=bag.tissue_type,
            lesion_uid=bag.lesion_uid,
            lineage=bag.lineage,
            subpop_enum=subpop_enum,
            program_id=program.program_id,
        )
        lesion_scores.append(ls)
        if ls.status == CONF_SCORE_OK:
            conf_vals = _compute_bag_subpop_confounders(bag, sp_idx, gate_axis_genes)
            l_key = str(bag.lesion_uid) if str(bag.lesion_uid) else (str(bag.library_uid) or f"__row_{bag_idx}__")
            conf_by_lesion.setdefault((bag.donor_uid, bag.tissue_type, l_key), []).append(conf_vals)

    conf_by_dt: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for (d_u, t_u, _l_u), rep_confs in conf_by_lesion.items():
        conf_by_dt.setdefault((d_u, t_u), []).append(np.mean(rep_confs, axis=0))

    agg_raw = aggregate_confirmatory_scores_by_patient(lesion_scores, direction=1)
    donor_cohort = agg_raw["donor_cohort"]
    raw_dt: Dict[str, float] = agg_raw["tumor_pair_dt"]
    raw_dn: Dict[str, float] = agg_raw["normal_pair_dn"]
    q_donors: List[str] = agg_raw["quartet_donors"]

    dt_245 = [v for d, v in raw_dt.items() if donor_cohort.get(d) == "GSE245552"]
    dt_164 = [v for d, v in raw_dt.items() if donor_cohort.get(d) == "GSE164522"]
    dt_all = list(raw_dt.values())

    mean_245 = float(np.mean(dt_245)) if dt_245 else float("nan")
    mean_164 = float(np.mean(dt_164)) if dt_164 else float("nan")
    mean_dev = float(np.mean(dt_all)) if dt_all else float("nan")

    n_q_164 = sum(1 for d in q_donors if donor_cohort.get(d) == "GSE164522")

    fail_reasons: List[str] = []
    if n_q_164 < int(min_164_quartets):
        fail_reasons.append(f"Q_GSE164522_LT_{min_164_quartets}({n_q_164})")

    same_sign = (
        len(dt_245) >= 1
        and len(dt_164) >= 1
        and math.isfinite(mean_245)
        and math.isfinite(mean_164)
        and abs(mean_245) > ZQ_MEAN_TOL
        and abs(mean_164) > ZQ_MEAN_TOL
        and (mean_245 * mean_164 > 0.0)
        and abs(mean_dev) > ZQ_MEAN_TOL
    )
    if not same_sign:
        fail_reasons.append("COHORT_MEANS_NOT_SAME_SIGN")

    if math.isfinite(mean_dev) and abs(mean_dev) > ZQ_MEAN_TOL:
        direction: Optional[int] = 1 if mean_dev > ZQ_MEAN_TOL else -1
    else:
        direction = None

    orient = float(direction) if direction is not None else 1.0
    oriented_dt_all = {d: orient * v for d, v in raw_dt.items()}
    oriented_q_dt = {d: orient * raw_dt[d] for d in q_donors}
    oriented_q_dn = {d: orient * raw_dn[d] for d in q_donors}

    nontie_vals = [v for v in oriented_dt_all.values() if abs(v) >= TIE_TOL]
    n_nontie = len(nontie_vals)
    if n_nontie > 0:
        nontie_conc = float(sum(1 for v in nontie_vals if v > 0.0)) / float(n_nontie)
    else:
        nontie_conc = float("nan")
    if n_nontie == 0 or (not math.isfinite(nontie_conc)) or nontie_conc < float(min_nontie_concordance):
        fail_reasons.append(f"NONTIE_CONCORDANCE_LT_{min_nontie_concordance:.2f}")

    sum_dt_q = float(sum(oriented_q_dt.values())) if q_donors else float("nan")
    sum_abs_dn_q = float(sum(abs(v) for v in oriented_q_dn.values())) if q_donors else float("nan")
    if (not q_donors) or (not math.isfinite(sum_dt_q)) or sum_dt_q <= 0.0:
        fail_reasons.append("SUM_Q_DT_NONPOSITIVE")
        bg_ratio_q = float("nan")
    else:
        bg_ratio_q = sum_abs_dn_q / sum_dt_q
        if not (sum_abs_dn_q < float(max_bg_ratio) * sum_dt_q):
            fail_reasons.append(f"BG_RATIO_GE_{max_bg_ratio:.2f}")

    u_own = [oriented_q_dt[d] - abs(oriented_q_dn[d]) for d in q_donors]
    z_q_own = compute_z_q(u_own) if len(u_own) >= 2 else float("nan")

    # Technical confounder guard |rho| < 0.50 across Dev tumor pairs
    pair_donors_sorted = sorted(oriented_dt_all.keys())
    y_dt: List[float] = []
    d_depth: List[float] = []
    d_ribo: List[float] = []
    d_hsp: List[float] = []
    for d in pair_donors_sorted:
        if (d, "PT") in conf_by_dt and (d, "LM") in conf_by_dt:
            pt_c = np.mean(conf_by_dt[(d, "PT")], axis=0)
            lm_c = np.mean(conf_by_dt[(d, "LM")], axis=0)
            y_dt.append(oriented_dt_all[d])
            d_depth.append(float(lm_c[0] - pt_c[0]))
            d_ribo.append(float(lm_c[1] - pt_c[1]))
            d_hsp.append(float(lm_c[2] - pt_c[2]))

    rho_depth = _safe_spearman_rho(y_dt, d_depth)
    rho_ribo = _safe_spearman_rho(y_dt, d_ribo)
    rho_hsp = _safe_spearman_rho(y_dt, d_hsp)

    if not (math.isfinite(rho_depth) and math.isfinite(rho_ribo) and math.isfinite(rho_hsp)):
        fail_reasons.append("TECH_CONFOUNDER_UNMEASURABLE_OR_UNDEFINED")
    elif max(abs(rho_depth), abs(rho_ribo), abs(rho_hsp)) >= float(max_confounder_abs_rho):
        fail_reasons.append(f"TECH_CONFOUNDER_ABS_RHO_GE_{max_confounder_abs_rho:.2f}")

    is_valid = (len(fail_reasons) == 0) and (direction in (-1, 1))
    return ScopeDevEvaluation(
        program_id=program.program_id,
        lineage=program.lineage,
        subpop_enum=subpop_enum,
        priority_rank=p_rank,
        is_valid=is_valid,
        fail_reasons=tuple(fail_reasons),
        direction=direction,
        dev_paired_mean_raw=mean_dev,
        mean_245_raw=mean_245,
        mean_164_raw=mean_164,
        n_pairs_245=len(dt_245),
        n_pairs_164=len(dt_164),
        n_pairs_total=len(dt_all),
        n_nontie_pairs=n_nontie,
        nontie_concordance=nontie_conc,
        quartet_donors=tuple(q_donors),
        n_quartet_total=len(q_donors),
        n_quartet_164=n_q_164,
        quartet_dt_by_donor=oriented_q_dt,
        quartet_dn_by_donor=oriented_q_dn,
        sum_dt_q=sum_dt_q,
        sum_abs_dn_q=sum_abs_dn_q,
        bg_ratio_q=bg_ratio_q,
        z_q_own=z_q_own,
        rho_depth=rho_depth,
        rho_ribo=rho_ribo,
        rho_hsp=rho_hsp,
        lesion_scores=tuple(lesion_scores),
    )


def bind_unique_scope_for_program(
    *,
    program_id: str,
    lineage: str,
    scope_evaluations: Mapping[str, ScopeDevEvaluation],
    min_shared_quartets: int = SCOPE_MIN_SHARED_QUARTETS,
    all_lineage_z_margin: float = SCOPE_ALL_LINEAGE_Z_MARGIN,
) -> ScopeBindingResult:
    """Bind a unique scope `G*` for one stable program under exact Branches A / B / C1 / C2 (Part 03 §3 item 5).

    - Branch A (`V_r` empty): discard program (`DISCARDED_NO_VALID_SCOPE`).
    - Branch B (`|V_r| == 1`): bind the unique valid scope.
    - Branch C (`|V_r| >= 2`): compute shared Dev quartet intersection `Q_cap = cap_{G in V_r} Q(P_r, G)`:
        * C1 (`|Q_cap| >= 5`): compute `Z_Q(P_r, G; Q_cap)` for every `G in V_r`.
          Prefer `All_<Lineage>` iff `All_<Lineage> in V_r` AND `max Z_Q < +inf`
          AND `Z_Q(All_<Lineage>) >= max Z_Q - 0.15`.
          Else maximize total-order tuple `(Z_Q(G; Q_cap), mean_{Q_cap}(D_T - |D_N|), -priority_rank(G))`
          (uniquely breaking even multiple `Z_Q == +inf` ties!).
        * C2 (`|Q_cap| < 5`): NEVER compare `Z_Q` across heterogeneous patient sets — select
          minimum static `priority_rank(G)` from `V_r`!
    """
    if lineage not in LINEAGE_ALL_ENUM:
        raise KeyError(f"Unknown canonical lineage {lineage!r}")
    all_enum = LINEAGE_ALL_ENUM[lineage]

    valid_evals = [
        ev
        for ev in scope_evaluations.values()
        if ev.is_valid
        and ev.direction in (-1, 1)
        and math.isfinite(ev.dev_paired_mean_raw)
        and abs(ev.dev_paired_mean_raw) > ZQ_MEAN_TOL
    ]
    valid_evals.sort(key=lambda e: int(e.priority_rank))
    valid_names = tuple(e.subpop_enum for e in valid_evals)

    # Branch A: no valid scope -> discard program cleanly
    if not valid_evals:
        return ScopeBindingResult(
            program_id=program_id,
            lineage=lineage,
            status=SCOPE_STATUS_DISCARDED,
            branch="A_NO_VALID_SCOPE",
            bound_scope=None,
            direction=None,
            valid_scopes=(),
            shared_quartet_donors=(),
            n_shared_quartets=0,
            z_q_on_shared={},
            mean_u_on_shared={},
            bound_priority_rank=None,
        )

    # Branch B: unique valid scope
    if len(valid_evals) == 1:
        only = valid_evals[0]
        direction = 1 if only.dev_paired_mean_raw > ZQ_MEAN_TOL else -1
        q_shared = tuple(sorted(only.quartet_donors))
        u_vals = [only.quartet_dt_by_donor[d] - abs(only.quartet_dn_by_donor[d]) for d in q_shared]
        z_map = {only.subpop_enum: compute_z_q(u_vals)} if len(u_vals) >= 2 else {}
        m_map = {only.subpop_enum: float(np.mean(u_vals))} if u_vals else {}
        return ScopeBindingResult(
            program_id=program_id,
            lineage=lineage,
            status=SCOPE_STATUS_BOUND,
            branch="B_UNIQUE_VALID",
            bound_scope=only.subpop_enum,
            direction=direction,
            valid_scopes=valid_names,
            shared_quartet_donors=q_shared,
            n_shared_quartets=len(q_shared),
            z_q_on_shared=z_map,
            mean_u_on_shared=m_map,
            bound_priority_rank=int(only.priority_rank),
        )

    # Branch C: >= 2 valid scopes -> compute shared quartet intersection Q_cap
    q_cap_set: set[str] = set(valid_evals[0].quartet_donors)
    for ev in valid_evals[1:]:
        q_cap_set &= set(ev.quartet_donors)
    q_cap = tuple(sorted(q_cap_set))

    # Branch C2: |Q_cap| < 5 -> static priority_rank fallback (DO NOT compare Z_Q across different patient sets!)
    if len(q_cap) < int(min_shared_quartets):
        winner = min(valid_evals, key=lambda e: int(e.priority_rank))
        direction = 1 if winner.dev_paired_mean_raw > ZQ_MEAN_TOL else -1
        return ScopeBindingResult(
            program_id=program_id,
            lineage=lineage,
            status=SCOPE_STATUS_BOUND,
            branch="C2_STATIC_PRIORITY_FALLBACK",
            bound_scope=winner.subpop_enum,
            direction=direction,
            valid_scopes=valid_names,
            shared_quartet_donors=q_cap,
            n_shared_quartets=len(q_cap),
            z_q_on_shared={},
            mean_u_on_shared={},
            bound_priority_rank=int(winner.priority_rank),
        )

    # Branch C1: |Q_cap| >= 5 -> compute Z_Q and mean(D_T - |D_N|) on exact shared set Q_cap
    z_q_shared: Dict[str, float] = {}
    mean_u_shared: Dict[str, float] = {}
    for ev in valid_evals:
        u_vec = [ev.quartet_dt_by_donor[d] - abs(ev.quartet_dn_by_donor[d]) for d in q_cap]
        z_q_shared[ev.subpop_enum] = compute_z_q(u_vec)
        mean_u_shared[ev.subpop_enum] = float(np.mean(u_vec))

    max_z = max(z_q_shared.values())
    if (
        all_enum in z_q_shared
        and (not math.isnan(max_z))
        and (max_z < math.inf)
        and (z_q_shared[all_enum] >= max_z - float(all_lineage_z_margin))
    ):
        winner = scope_evaluations[all_enum]
        branch_name = "C1_ALL_LINEAGE_PREFERRED"
    else:
        winner = max(
            valid_evals,
            key=lambda e: (
                z_q_shared[e.subpop_enum],
                mean_u_shared[e.subpop_enum],
                -int(e.priority_rank),
            ),
        )
        branch_name = "C1_TOTAL_ORDER"

    direction = 1 if winner.dev_paired_mean_raw > ZQ_MEAN_TOL else -1
    return ScopeBindingResult(
        program_id=program_id,
        lineage=lineage,
        status=SCOPE_STATUS_BOUND,
        branch=branch_name,
        bound_scope=winner.subpop_enum,
        direction=direction,
        valid_scopes=valid_names,
        shared_quartet_donors=q_cap,
        n_shared_quartets=len(q_cap),
        z_q_on_shared=z_q_shared,
        mean_u_on_shared=mean_u_shared,
        bound_priority_rank=int(winner.priority_rank),
    )


__all__ = [
    "DEV_MAX_BG_RATIO",
    "DEV_MAX_CONFOUNDER_ABS_RHO",
    "DEV_MIN_164_QUARTETS",
    "DEV_MIN_NONTIE_CONCORDANCE",
    "DiscoveredStableProgram",
    "FoldNMFConsensusResult",
    "NMF_MAX_CELLS_PER_DONOR_TISSUE",
    "NMF_MAX_ITER",
    "NMF_MIN_CROSS_FOLD_COSINE",
    "NMF_MIN_WITHIN_FOLD_SILHOUETTE",
    "NMF_N_COMPONENTS",
    "NMF_N_HVG",
    "NMF_N_RESTARTS",
    "NMF_OUTLIER_COSINE_DIST_MAX",
    "NMF_SIGMA_FLOOR",
    "NMF_TOL",
    "NMF_TOP_GENES",
    "SCOPE_ALL_LINEAGE_Z_MARGIN",
    "SCOPE_MIN_SHARED_QUARTETS",
    "SCOPE_STATUS_BOUND",
    "SCOPE_STATUS_DISCARDED",
    "ScopeBindingResult",
    "ScopeDevEvaluation",
    "TIE_TOL",
    "ZQ_MEAN_TOL",
    "ZQ_SD_TOL",
    "align_and_synthesize_cross_fold_programs",
    "bind_unique_scope_for_program",
    "compute_cluster_cosine_silhouettes",
    "compute_z_q",
    "cosine_similarity",
    "deterministic_cosine_kmedoids",
    "discover_consensus_nmf_programs_for_lineage",
    "evaluate_program_scope_on_dev",
    "run_within_fold_consensus_nmf",
    "sample_fold_cells_balanced",
    "select_donor_equal_weight_hvgs",
    "unscale_nmf_factor_to_expr",
]

"""Inner-fold exclusive training axis G_tr(T_k), 512 HVG, exact PCA-32, and Ridge-CPCA.

Implements V2.7 Master Specification §1.3 items 1 & 5, Part 04 §1, and Test 9:
- For inner fold k, G_tr(T_k) is the exact lexicographically sorted intersection of static
  measured genes (m_g(b) == 1) strictly across T_k = T \\ V_k (NEVER inspecting V_k or D_f!),
  excluding mitochondrial (`MT-`), ribosomal (`RPS`, `RPL`), hemoglobin (`HBA`, `HBB`), and
  V(D)J variable segments (`IGHV`, `IGKV`, `IGLV`, `TRAV`, `TRBV`, `TRDV`, `TRGV`).
- Single-cell normalization strictly on observed genes of G_tr(T_k):
  - `raw_counts` or `linear_cp10k`: sum observed genes to L_c, rescale to 1e4/L_c, apply log1p.
  - `log1p_cp10k`: exact sparse `expm1` to linear scale first, then subset-renormalize to 1e4
    and apply log1p (prior cell scaling factor cancels algebraically).
- Selects top 512 HVGs strictly on T_k (deterministic variance ranking with gene-name tie-break),
  standardizes on T_k, fits exact 32-dim PCA with canonical eigenvector signs (`V_k in R^{512x32}`).
- Inference coverage & conditioning gate:
  - Requires `r_cov_k = |O| / |H_k| >= 0.95` AND `sigma_min(V_{k,O}^T V_{k,O}) >= 0.50`.
  - Full-measured (`|O| == |H_k|`): exact projection `A_{k,O} = V_k^T` (zero ridge shrinkage).
  - Missing-measured (`|O| < |H_k|`, gate passed): Ridge-CPCA
    `A_{k,O} = (V_{k,O}^T V_{k,O} + 1e-3 I_d)^{-1} V_{k,O}^T`.
  - Exact gene attribution operator: `w_gene = A_{k,O}^T W_proj^T beta` so that
    `sum_{g in O} w_gene[g] * z_tilde[g] == s_b - beta_0` to machine precision!
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.infra.firewall import guarded_open, validate_path_access


EXCLUDED_TRAIN_AXIS_PREFIXES: Tuple[str, ...] = (
    "MT-",
    "RPS",
    "RPL",
    "HBA",
    "HBB",
    "IGHV",
    "IGKV",
    "IGLV",
    "TRAV",
    "TRBV",
    "TRDV",
    "TRGV",
)

_EXCLUDED_GENE_RE = re.compile(
    r"^(?:" + "|".join(re.escape(p) for p in EXCLUDED_TRAIN_AXIS_PREFIXES) + r")"
)

PCA_DEFAULT_N_HVG: int = 512
PCA_DEFAULT_N_COMPONENTS: int = 32
PCA_MIN_COVERAGE_FRACTION: float = 0.95
PCA_MIN_SIGMA_MIN: float = 0.50
PCA_RIDGE_LAMBDA: float = 1e-3

ABSTAIN_PCA_COVERAGE = "ABSTAIN_PCA_LOW_HVG_COVERAGE"
ABSTAIN_PCA_CONDITIONING = "ABSTAIN_PCA_LOW_SIGMA_MIN"


def is_excluded_train_axis_gene(gene: str) -> bool:
    """Return True iff `gene` belongs to MT-, RPS/RPL, HBA/HBB, or V(D)J variable segments."""
    return bool(_EXCLUDED_GENE_RE.match(str(gene)))


@dataclass(frozen=True)
class BagExpressionInput:
    """Canonical in-memory representation of one lineage bag (cells x genes) + static mask."""

    cohort_id: str
    donor_uid: str
    tissue_type: str  # "PT" | "LM" | "NC" | "NL"
    lesion_uid: str
    library_uid: str
    lineage: str  # "T_NK" | "Myeloid" | "B_Plasma" | "PanImmune"
    barcodes: np.ndarray  # (n_cells,) str
    genes: np.ndarray  # (n_genes,) str aligned canonical symbols
    matrix: sp.csr_matrix  # (n_cells, n_genes) raw_counts | linear_cp10k | log1p_cp10k
    value_scale: str  # "raw_counts" | "linear_cp10k" | "log1p_cp10k"
    measured_genes: FrozenSet[str]
    is_eligible: bool = True
    bag_status: str = "ELIGIBLE"
    mask_sha256: str = ""
    extra_metadata: Dict[str, Any] = field(default_factory=dict)
    _content_sha_cache: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Deep-copy CSR & freeze all underlying buffers so caller aliases cannot mutate expression
        # and cause stale `_content_sha_cache` hits!
        mat = self.matrix.tocsr().copy()
        if not mat.has_sorted_indices:
            mat.sort_indices()
        for buf in (mat.data, mat.indices, mat.indptr):
            if buf.flags.writeable:
                buf.setflags(write=False)
        object.__setattr__(self, "matrix", mat)

        bc = np.array(self.barcodes, dtype=object, copy=True)
        bc.setflags(write=False)
        object.__setattr__(self, "barcodes", bc)

        gn = np.array(self.genes, dtype=object, copy=True)
        gn.setflags(write=False)
        object.__setattr__(self, "genes", gn)

    @property
    def bag_key(self) -> str:
        return f"{self.library_uid}::{self.lineage}"

    @property
    def n_cells(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.matrix.shape[1])

    def content_sha256(self) -> str:
        """Deterministic SHA-256 over barcodes, genes, measured mask, value_scale, and CSR bytes."""
        mat = self.matrix
        is_immutable = (
            isinstance(mat, sp.csr_matrix)
            and (not mat.data.flags.writeable)
            and (not mat.indices.flags.writeable)
            and (not mat.indptr.flags.writeable)
            and (not self.barcodes.flags.writeable)
            and (not self.genes.flags.writeable)
        )
        cache_sig = (
            id(mat),
            id(mat.data),
            id(mat.indices),
            id(mat.indptr),
            id(self.barcodes),
            id(self.genes),
            id(self.measured_genes),
            self.cohort_id,
            self.library_uid,
            self.lineage,
            self.value_scale,
        )
        if is_immutable and self._content_sha_cache.get("sig") == cache_sig:
            return str(self._content_sha_cache["sha"])

        h = hashlib.sha256()
        h.update(f"{self.cohort_id}|{self.library_uid}|{self.lineage}|{self.value_scale}|".encode("utf-8"))
        h.update("\n".join(str(b) for b in self.barcodes).encode("utf-8"))
        h.update(b"\x00")
        h.update("\n".join(str(g) for g in self.genes).encode("utf-8"))
        h.update(b"\x00")
        h.update("\n".join(sorted(self.measured_genes)).encode("utf-8"))
        h.update(b"\x00")
        mat_csr = mat.tocsr()
        if not mat_csr.has_sorted_indices:
            mat_csr = mat_csr.copy()
            mat_csr.sort_indices()
        h.update(np.asarray(mat_csr.shape, dtype=np.int64).tobytes())
        h.update(mat_csr.indptr.astype(np.int64, copy=False).tobytes())
        h.update(mat_csr.indices.astype(np.int64, copy=False).tobytes())
        h.update(mat_csr.data.astype(np.float64, copy=False).tobytes())
        digest = h.hexdigest()
        if is_immutable:
            self._content_sha_cache["sig"] = cache_sig
            self._content_sha_cache["sha"] = digest
        return digest


def load_lineage_bags_from_m1_m2(
    repo_root: Path,
    *,
    lineage: Optional[str] = None,
    donor_uids: Optional[Iterable[str]] = None,
    eligible_only: bool = True,
    stage: str = "M4_TIER0_TIER1",
) -> Tuple[list[BagExpressionInput], list[Path]]:
    """Load M2 pure-lineage bags directly from M1 compact bundles + M2 gate fates via firewall.

    When `donor_uids` is provided, ONLY reads files belonging to those donors (critical for
    anti-leakage isolation in LOCO and outer-fold holdout tests!).
    Returns `(bags, accessed_input_paths)` so callers can register complete ProvenanceDAG edges.
    """
    root = repo_root.resolve()
    index_path = root / "artifacts" / "m2" / "lineage_bags_index.parquet"
    validate_path_access(index_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    df = pd.read_parquet(index_path)

    is_pan_immune = lineage == "PanImmune"
    if lineage is not None and not is_pan_immune:
        df = df[df["lineage"] == lineage]
    if donor_uids is not None:
        allowed_donors = set(donor_uids)
        df = df[df["donor_uid"].isin(allowed_donors)]
    if eligible_only and not is_pan_immune:
        df = df[df["is_eligible"].astype(bool)]

    df = df.sort_values(["cohort_id", "donor_uid", "tissue_type", "lesion_uid", "library_uid", "lineage"]).reset_index(
        drop=True
    )

    accessed_paths: list[Path] = [index_path]
    seen_paths: set[Path] = {index_path}

    # Cache loaded library bundles in-memory within this call (for PanImmune / multi-lineage reuse)
    lib_cache: dict[str, tuple[dict[str, Any], sp.csr_matrix, pd.DataFrame]] = {}

    bags: list[BagExpressionInput] = []
    if is_pan_immune:
        # Pool ALL 3 canonical pure immune lineages (T_NK, Myeloid, B_Plasma) per library into ONE PanImmune bag
        pure_labels = {"pure_T_NK", "pure_Myeloid", "pure_B_Plasma"}
        lib_rows = df.drop_duplicates(subset=["library_uid"], keep="first").sort_values(
            ["cohort_id", "donor_uid", "tissue_type", "lesion_uid", "library_uid"]
        )
        for row in lib_rows.itertuples(index=False):
            lib_uid = str(row.library_uid)
            meta_path = (root / str(row.m1_meta_rel_path)).resolve()
            mat_path = (root / str(row.m1_matrix_rel_path)).resolve()
            fates_path = (root / str(row.m2_gate_fates_rel_path)).resolve()

            with guarded_open(meta_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
                meta = json.loads(fh.read().decode("utf-8"))
            validate_path_access(mat_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
            mat = sp.load_npz(mat_path).tocsr()
            validate_path_access(fates_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
            fates_df = pd.read_parquet(fates_path)
            for p in (meta_path, mat_path, fates_path):
                if p not in seen_paths:
                    seen_paths.add(p)
                    accessed_paths.append(p)

            sub_fates = fates_df[fates_df["final_fate"].isin(pure_labels)].sort_values("qc_pass_cell_idx")
            pure_rows = sub_fates["qc_pass_cell_idx"].to_numpy(dtype=np.int64)
            pure_barcodes = sub_fates["barcode"].astype(str).to_numpy(dtype=object)
            n_pan = int(pure_rows.size)
            pan_eligible = n_pan >= 50
            if eligible_only and not pan_eligible:
                continue
            sub_mat = mat[pure_rows, :].tocsr()
            genes_arr = np.asarray(meta["genes"], dtype=object)
            measured_genes = frozenset(str(g) for g in meta["mask"]["measured_genes"])
            bags.append(
                BagExpressionInput(
                    cohort_id=str(row.cohort_id),
                    donor_uid=str(row.donor_uid),
                    tissue_type=str(row.tissue_type),
                    lesion_uid=str(row.lesion_uid),
                    library_uid=lib_uid,
                    lineage="PanImmune",
                    barcodes=pure_barcodes,
                    genes=genes_arr,
                    matrix=sub_mat,
                    value_scale=str(meta["value_scale"]),
                    measured_genes=measured_genes,
                    is_eligible=pan_eligible,
                    bag_status="ELIGIBLE" if pan_eligible else "ABSTAIN_LOW_CELL_COUNT",
                    mask_sha256=str(row.mask_sha256),
                    extra_metadata={"pooled_lineages": ["T_NK", "Myeloid", "B_Plasma"]},
                )
            )
        return bags, accessed_paths

    for row in df.itertuples(index=False):
        lib_uid = str(row.library_uid)
        meta_path = (root / str(row.m1_meta_rel_path)).resolve()
        mat_path = (root / str(row.m1_matrix_rel_path)).resolve()
        fates_path = (root / str(row.m2_gate_fates_rel_path)).resolve()

        if lib_uid not in lib_cache:
            with guarded_open(meta_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
                meta = json.loads(fh.read().decode("utf-8"))
            validate_path_access(mat_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
            mat = sp.load_npz(mat_path).tocsr()
            validate_path_access(fates_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
            fates_df = pd.read_parquet(fates_path)
            lib_cache[lib_uid] = (meta, mat, fates_df)
            for p in (meta_path, mat_path, fates_path):
                if p not in seen_paths:
                    seen_paths.add(p)
                    accessed_paths.append(p)
        else:
            meta, mat, fates_df = lib_cache[lib_uid]

        lin = str(row.lineage)
        pure_label = f"pure_{lin}"
        pure_rows = fates_df.loc[fates_df["final_fate"] == pure_label, "qc_pass_cell_idx"].to_numpy(dtype=np.int64)
        pure_barcodes = fates_df.loc[fates_df["final_fate"] == pure_label, "barcode"].astype(str).to_numpy(dtype=object)
        sub_mat = mat[pure_rows, :].tocsr()
        genes_arr = np.asarray(meta["genes"], dtype=object)
        measured_genes = frozenset(str(g) for g in meta["mask"]["measured_genes"])

        bags.append(
            BagExpressionInput(
                cohort_id=str(row.cohort_id),
                donor_uid=str(row.donor_uid),
                tissue_type=str(row.tissue_type),
                lesion_uid=str(row.lesion_uid),
                library_uid=lib_uid,
                lineage=lin,
                barcodes=pure_barcodes,
                genes=genes_arr,
                matrix=sub_mat,
                value_scale=str(meta["value_scale"]),
                measured_genes=measured_genes,
                is_eligible=bool(row.is_eligible),
                bag_status=str(row.bag_status),
                mask_sha256=str(row.mask_sha256),
            )
        )

    return bags, accessed_paths


def compute_inner_fold_train_axis(
    train_bags: Sequence[BagExpressionInput],
) -> Tuple[Tuple[str, ...], str]:
    """Compute G_tr(T_k): exact intersection of static measured genes across T_k minus exclusions.

    Returns `(sorted_axis_genes, axis_sha256)`.
    """
    if not train_bags:
        raise ValueError("Cannot compute inner-fold training axis from an empty bag list.")

    common: Optional[set[str]] = None
    for bag in train_bags:
        lib_measured = set(bag.measured_genes) & set(str(g) for g in bag.genes)
        if common is None:
            common = lib_measured
        else:
            common &= lib_measured

    assert common is not None
    filtered = tuple(sorted(g for g in common if not is_excluded_train_axis_gene(g)))
    if not filtered:
        raise ValueError("Inner-fold training axis intersection G_tr(T_k) is empty after exclusions.")
    sha = hashlib.sha256("\n".join(filtered).encode("utf-8")).hexdigest()
    return filtered, sha


def normalize_bag_on_gene_axis(
    bag: BagExpressionInput,
    axis_genes: Sequence[str],
    *,
    scale_factor: float = 10000.0,
) -> Tuple[sp.csr_matrix, Tuple[str, ...], np.ndarray]:
    """Normalize a single bag's cells to `log1p_cp10k` strictly over observed genes of `axis_genes`.

    Returns:
      - `X_log`: CSR matrix `(n_cells, n_observed)` of `log1p_cp10k` (float64)
      - `observed_genes`: tuple of gene names present in `axis_genes cap measured_genes(bag)` in `axis_genes` order
      - `axis_positions`: int64 array of positions of `observed_genes` within `axis_genes`
    """
    lib_genes = [str(g) for g in bag.genes]
    lib_gene_to_idx = {g: i for i, g in enumerate(lib_genes)}
    measured = bag.measured_genes

    obs_genes: list[str] = []
    axis_pos: list[int] = []
    lib_cols: list[int] = []
    for pos, g in enumerate(axis_genes):
        if g in measured and g in lib_gene_to_idx:
            obs_genes.append(g)
            axis_pos.append(pos)
            lib_cols.append(lib_gene_to_idx[g])

    axis_pos_arr = np.asarray(axis_pos, dtype=np.int64)
    if not lib_cols or bag.n_cells == 0:
        empty = sp.csr_matrix((bag.n_cells, len(lib_cols)), dtype=np.float64)
        return empty, tuple(obs_genes), axis_pos_arr

    col_idx = np.asarray(lib_cols, dtype=np.int64)
    sub = bag.matrix[:, col_idx].astype(np.float64, copy=True).tocsr()
    sub.eliminate_zeros()

    if bag.value_scale == "log1p_cp10k":
        if sub.nnz > 0:
            np.expm1(sub.data, out=sub.data)
    elif bag.value_scale not in {"raw_counts", "linear_cp10k"}:
        raise ValueError(f"Unsupported value_scale={bag.value_scale!r} in bag {bag.bag_key}")

    row_sums = np.asarray(sub.sum(axis=1), dtype=np.float64).ravel()
    inv_scale = np.zeros_like(row_sums)
    pos_mask = row_sums > 0.0
    inv_scale[pos_mask] = float(scale_factor) / row_sums[pos_mask]

    if sub.nnz > 0:
        row_nnz = np.diff(sub.indptr)
        sub.data *= np.repeat(inv_scale, row_nnz)
        np.log1p(sub.data, out=sub.data)

    return sub, tuple(obs_genes), axis_pos_arr


@dataclass
class PCABagTransformResult:
    """Result of transforming one bag through one fold's PCA / Ridge-CPCA encoder."""

    bag_key: str
    gate_passed: bool
    abstain_reason: Optional[str]
    r_cov: float
    sigma_min: float
    used_ridge_cpca: bool
    n_observed_hvg: int
    n_total_hvg: int
    embeddings: Optional[np.ndarray]  # (n_cells, n_components) float32
    observed_hvg_genes: Tuple[str, ...]
    observed_hvg_indices: np.ndarray  # int64 indices into fold HVG list
    projection_operator: Optional[np.ndarray]  # A_{k,O}: (n_components, |O|) float64
    z_observed: Optional[np.ndarray]  # (n_cells, |O|) float64 (optional; kept lightweight unless requested)


class FoldPCAEncoder:
    """Deterministic inner-fold PCA-32 encoder with exact full-gene parity and Ridge-CPCA."""

    def __init__(
        self,
        *,
        train_axis_genes: Tuple[str, ...],
        train_axis_sha256: str,
        hvg_genes: Tuple[str, ...],
        mean: np.ndarray,
        std: np.ndarray,
        components: np.ndarray,  # V_k: (n_hvg, n_components) orthonormal columns (float64)
        explained_variance: np.ndarray,
        n_train_cells: int,
        min_coverage: float = PCA_MIN_COVERAGE_FRACTION,
        min_sigma_min: float = PCA_MIN_SIGMA_MIN,
        ridge_lambda: float = PCA_RIDGE_LAMBDA,
    ) -> None:
        self.train_axis_genes = tuple(train_axis_genes)
        self.train_axis_sha256 = str(train_axis_sha256)
        self.hvg_genes = tuple(hvg_genes)
        self.hvg_index = {g: i for i, g in enumerate(self.hvg_genes)}
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.components = np.asarray(components, dtype=np.float64)
        self.explained_variance = np.asarray(explained_variance, dtype=np.float64)
        self.n_train_cells = int(n_train_cells)
        self.min_coverage = float(min_coverage)
        self.min_sigma_min = float(min_sigma_min)
        self.ridge_lambda = float(ridge_lambda)

    @property
    def n_hvg(self) -> int:
        return len(self.hvg_genes)

    @property
    def n_components(self) -> int:
        return int(self.components.shape[1])

    def state_sha256(self) -> str:
        """Exact cryptographic digest of training axis, HVGs, standardization stats, and PCA loadings."""
        h = hashlib.sha256()
        h.update(self.train_axis_sha256.encode("utf-8"))
        h.update(b"\x00")
        h.update("\n".join(self.hvg_genes).encode("utf-8"))
        h.update(b"\x00")
        h.update(self.mean.tobytes())
        h.update(self.std.tobytes())
        h.update(self.components.tobytes())
        return h.hexdigest()

    @classmethod
    def fit(
        cls,
        train_bags: Sequence[BagExpressionInput],
        *,
        n_hvg: int = PCA_DEFAULT_N_HVG,
        n_components: int = PCA_DEFAULT_N_COMPONENTS,
        min_coverage: float = PCA_MIN_COVERAGE_FRACTION,
        min_sigma_min: float = PCA_MIN_SIGMA_MIN,
        ridge_lambda: float = PCA_RIDGE_LAMBDA,
        scale_factor: float = 10000.0,
        allow_dim_reduction: bool = False,
    ) -> "FoldPCAEncoder":
        """Fit G_tr(T_k), 512 HVG, standardization, and exact 32-dim PCA strictly on T_k."""
        axis_genes, axis_sha = compute_inner_fold_train_axis(train_bags)
        n_axis = len(axis_genes)
        if n_axis == 0:
            raise ValueError("Empty training axis.")
        if not allow_dim_reduction and n_axis < int(n_hvg):
            raise ValueError(
                f"Training axis has only {n_axis} genes < required n_hvg={int(n_hvg)}; "
                f"pass allow_dim_reduction=True explicitly to allow shrinking."
            )

        # Pass 1: exact online moments E[X] and E[X^2] over ALL cells in T_k on G_tr(T_k)
        # without ever stacking the full (N_cells x 20k) dense matrix into RAM!
        sum_x = np.zeros(n_axis, dtype=np.float64)
        sum_x2 = np.zeros(n_axis, dtype=np.float64)
        total_cells = 0
        bag_norm_cache: list[sp.csr_matrix] = []

        for bag in train_bags:
            x_log, obs_genes, axis_pos = normalize_bag_on_gene_axis(
                bag, axis_genes, scale_factor=scale_factor
            )
            if len(obs_genes) != n_axis:
                raise RuntimeError(
                    f"Training bag {bag.bag_key} missing genes from its own intersection G_tr(T_k): "
                    f"{len(obs_genes)} != {n_axis}"
                )
            bag_norm_cache.append(x_log)
            total_cells += x_log.shape[0]
            if x_log.nnz > 0:
                sum_x += np.asarray(x_log.sum(axis=0), dtype=np.float64).ravel()
                x_sq = x_log.copy()
                x_sq.data = x_sq.data * x_sq.data
                sum_x2 += np.asarray(x_sq.sum(axis=0), dtype=np.float64).ravel()

        if total_cells < 2:
            raise ValueError(f"Need >= 2 cells in T_k to fit PCA, got {total_cells}")

        mean_all = sum_x / float(total_cells)
        # Population variance E[X^2] - E[X]^2 (clipped at 0 for fp noise)
        var_all = np.maximum(0.0, (sum_x2 / float(total_cells)) - mean_all * mean_all)

        # Deterministic HVG selection: descending variance, lexicographic gene name tie-break
        k_hvg = min(int(n_hvg), n_axis)
        max_avail_comp = min(k_hvg, total_cells - 1)
        if not allow_dim_reduction and max_avail_comp < int(n_components):
            raise ValueError(
                f"Cannot fit required n_components={int(n_components)} with k_hvg={k_hvg} and "
                f"total_cells={total_cells} (max available={max_avail_comp}); "
                f"pass allow_dim_reduction=True explicitly to allow shrinking."
            )
        order = sorted(range(n_axis), key=lambda idx: (-float(var_all[idx]), axis_genes[idx]))
        hvg_idx = np.asarray(order[:k_hvg], dtype=np.int64)
        hvg_genes = tuple(axis_genes[int(i)] for i in hvg_idx)

        # Extract compact dense (N_tr x k_hvg) standardization & exact Gram matrix Z^T Z
        mu = mean_all[hvg_idx].copy()
        # Unbiased sample std on T_k (ddof=1), safe fallback 1.0 when constant
        sample_var = var_all[hvg_idx] * (float(total_cells) / float(total_cells - 1))
        raw_std = np.sqrt(np.maximum(0.0, sample_var))
        sigma = np.where(raw_std > 1e-8, raw_std, 1.0)
        inv_sigma = 1.0 / sigma

        # Accumulate exact centered-standardized Gram matrix G = Z^T Z in float64 chunk-by-bag
        gram = np.zeros((k_hvg, k_hvg), dtype=np.float64)
        for x_log in bag_norm_cache:
            if x_log.shape[0] == 0:
                continue
            sub_dense = x_log[:, hvg_idx].toarray().astype(np.float64, copy=False)
            z_chunk = (sub_dense - mu) * inv_sigma
            gram += z_chunk.T @ z_chunk

        # Symmetrize exactly and eigendecompose the (k_hvg x k_hvg) covariance matrix
        cov = 0.5 * (gram + gram.T) / float(total_cells - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Sort eigenvalues descending
        desc = np.argsort(eigvals)[::-1]
        d_eff = min(int(n_components), k_hvg, total_cells - 1)
        top_vals = np.maximum(0.0, eigvals[desc[:d_eff]])
        top_vecs = eigvecs[:, desc[:d_eff]].copy()  # (k_hvg, d_eff)

        # Canonicalize eigenvector signs deterministically (largest-magnitude entry strictly > 0)
        for j in range(d_eff):
            col = top_vecs[:, j]
            pivot = int(np.argmax(np.abs(col)))
            if col[pivot] < 0.0:
                top_vecs[:, j] = -col

        return cls(
            train_axis_genes=axis_genes,
            train_axis_sha256=axis_sha,
            hvg_genes=hvg_genes,
            mean=mu,
            std=sigma,
            components=top_vecs,
            explained_variance=top_vals,
            n_train_cells=total_cells,
            min_coverage=min_coverage,
            min_sigma_min=min_sigma_min,
            ridge_lambda=ridge_lambda,
        )

    def build_projection_operator(
        self,
        measured_genes: FrozenSet[str],
        available_lib_genes: Optional[FrozenSet[str]] = None,
    ) -> Tuple[bool, Optional[str], float, float, bool, Tuple[str, ...], np.ndarray, Optional[np.ndarray]]:
        """Evaluate coverage & conditioning gates and build exact or Ridge-CPCA operator A_{k,O}."""
        present_set = measured_genes if available_lib_genes is None else (measured_genes & available_lib_genes)
        obs_indices: list[int] = []
        obs_names: list[str] = []
        for idx, g in enumerate(self.hvg_genes):
            if g in present_set:
                obs_indices.append(idx)
                obs_names.append(g)

        n_hvg = self.n_hvg
        r_cov = float(len(obs_indices)) / float(n_hvg) if n_hvg > 0 else 0.0
        obs_idx_arr = np.asarray(obs_indices, dtype=np.int64)

        if r_cov < self.min_coverage:
            return (
                False,
                ABSTAIN_PCA_COVERAGE,
                r_cov,
                0.0,
                False,
                tuple(obs_names),
                obs_idx_arr,
                None,
            )

        v_obs = self.components[obs_idx_arr, :]  # (|O|, d)
        gram_obs = v_obs.T @ v_obs  # (d, d)
        svals = np.linalg.svd(gram_obs, compute_uv=False)
        sigma_min = float(svals[-1]) if svals.size > 0 else 0.0

        if sigma_min < self.min_sigma_min:
            return (
                False,
                ABSTAIN_PCA_CONDITIONING,
                r_cov,
                sigma_min,
                False,
                tuple(obs_names),
                obs_idx_arr,
                None,
            )

        if len(obs_indices) == n_hvg:
            # Full-measured: exact V_k^T with ZERO ridge shrinkage
            a_op = self.components.T.copy()  # (d, n_hvg)
            used_ridge = False
        else:
            # Missing-measured: Ridge-CPCA A_{k,O} = (V_{k,O}^T V_{k,O} + 1e-3 I_d)^{-1} V_{k,O}^T
            reg_gram = gram_obs + self.ridge_lambda * np.eye(self.n_components, dtype=np.float64)
            a_op = np.linalg.solve(reg_gram, v_obs.T)  # (d, |O|)
            used_ridge = True

        return (
            True,
            None,
            r_cov,
            sigma_min,
            used_ridge,
            tuple(obs_names),
            obs_idx_arr,
            a_op,
        )

    def transform_bag(
        self,
        bag: BagExpressionInput,
        *,
        scale_factor: float = 10000.0,
        return_z_observed: bool = False,
    ) -> PCABagTransformResult:
        """Transform a single bag into PCA-32 space (or abstain on coverage/conditioning gate)."""
        avail_genes = frozenset(str(g) for g in bag.genes)
        (
            gate_ok,
            abstain_reason,
            r_cov,
            sigma_min,
            used_ridge,
            obs_hvg_names,
            obs_hvg_idx,
            a_op,
        ) = self.build_projection_operator(bag.measured_genes, available_lib_genes=avail_genes)

        if not gate_ok or a_op is None:
            return PCABagTransformResult(
                bag_key=bag.bag_key,
                gate_passed=False,
                abstain_reason=abstain_reason,
                r_cov=r_cov,
                sigma_min=sigma_min,
                used_ridge_cpca=used_ridge,
                n_observed_hvg=len(obs_hvg_names),
                n_total_hvg=self.n_hvg,
                embeddings=None,
                observed_hvg_genes=obs_hvg_names,
                observed_hvg_indices=obs_hvg_idx,
                projection_operator=None,
                z_observed=None,
            )

        # Normalize strictly on bag's observed genes inside G_tr(T_k)
        x_log, obs_axis_genes, _ = normalize_bag_on_gene_axis(
            bag, self.train_axis_genes, scale_factor=scale_factor
        )
        obs_axis_map = {g: i for i, g in enumerate(obs_axis_genes)}
        hvg_cols_in_axis = np.asarray([obs_axis_map[g] for g in obs_hvg_names], dtype=np.int64)

        x_hvg = x_log[:, hvg_cols_in_axis].toarray().astype(np.float64, copy=False)
        z_obs = (x_hvg - self.mean[obs_hvg_idx]) / self.std[obs_hvg_idx]  # (n_cells, |O|)
        emb64 = z_obs @ a_op.T  # (n_cells, d)

        return PCABagTransformResult(
            bag_key=bag.bag_key,
            gate_passed=True,
            abstain_reason=None,
            r_cov=r_cov,
            sigma_min=sigma_min,
            used_ridge_cpca=used_ridge,
            n_observed_hvg=len(obs_hvg_names),
            n_total_hvg=self.n_hvg,
            embeddings=emb64.astype(np.float32),
            observed_hvg_genes=obs_hvg_names,
            observed_hvg_indices=obs_hvg_idx,
            projection_operator=a_op,
            z_observed=z_obs if return_z_observed else None,
        )

    def compute_exact_gene_attribution(
        self,
        transform_result: PCABagTransformResult,
        *,
        cell_weights: np.ndarray,
        w_proj: np.ndarray,
        beta: np.ndarray,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute exact gene weight vector `A_{k,O}^T W_proj^T beta` and per-gene bag attribution.

        Given cell attention weights `a_c` (summing to 1), projection matrix `W_proj (d_proj, d_pca)`,
        and linear head weights `beta (d_proj,)`, returns:
          - `gene_weights`: `{gene: (A_{k,O}^T W_proj^T beta)_g}`
          - `gene_attributions`: `{gene: gene_weights[g] * z_tilde_g}`
        whose sum `sum_g gene_attributions[g]` equals `s_b - beta_0` EXACTLY!
        """
        if not transform_result.gate_passed or transform_result.projection_operator is None:
            raise ValueError("Cannot compute gene attribution on an abstained PCA transform.")
        if transform_result.z_observed is None:
            raise ValueError("compute_exact_gene_attribution requires transform_bag(..., return_z_observed=True).")

        a_op = np.asarray(transform_result.projection_operator, dtype=np.float64)  # (d_pca, |O|)
        wp = np.asarray(w_proj, dtype=np.float64)  # (d_proj, d_pca)
        b = np.asarray(beta, dtype=np.float64).reshape(-1)  # (d_proj,)
        attn = np.asarray(cell_weights, dtype=np.float64).reshape(-1)  # (n_cells,)

        # Exact operator: A_{k,O}^T @ W_proj^T @ beta  -> shape (|O|,)
        pca_weights = wp.T @ b  # (d_pca,)
        gene_w = a_op.T @ pca_weights  # (|O|,)

        # Attention-weighted average standardized gene expression z_tilde_O
        z_tilde = attn @ transform_result.z_observed  # (|O|,)
        gene_attr = gene_w * z_tilde

        genes = transform_result.observed_hvg_genes
        weight_map = {g: float(w) for g, w in zip(genes, gene_w)}
        attr_map = {g: float(v) for g, v in zip(genes, gene_attr)}
        return weight_map, attr_map

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_axis_sha256": self.train_axis_sha256,
            "n_train_axis_genes": len(self.train_axis_genes),
            "hvg_genes": list(self.hvg_genes),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "components": self.components.tolist(),
            "explained_variance": self.explained_variance.tolist(),
            "n_train_cells": self.n_train_cells,
            "min_coverage": self.min_coverage,
            "min_sigma_min": self.min_sigma_min,
            "ridge_lambda": self.ridge_lambda,
            "state_sha256": self.state_sha256(),
        }

    def save_npz(self, path: Path, *, stage: str = "M4_TIER0_TIER1", repo_root: Optional[Path] = None) -> None:
        """Persist fold PCA state via firewall-validated path."""
        path.parent.mkdir(parents=True, exist_ok=True)
        resolved = validate_path_access(path, stage=stage, mode="wb", repo_root=repo_root)
        np.savez_compressed(
            resolved,
            train_axis_genes=np.asarray(self.train_axis_genes, dtype=str),
            train_axis_sha256=np.asarray([self.train_axis_sha256], dtype=str),
            hvg_genes=np.asarray(self.hvg_genes, dtype=str),
            mean=self.mean,
            std=self.std,
            components=self.components,
            explained_variance=self.explained_variance,
            scalars=np.asarray(
                [self.n_train_cells, self.min_coverage, self.min_sigma_min, self.ridge_lambda],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load_npz(cls, path: Path, *, stage: str = "M4_TIER0_TIER1", repo_root: Optional[Path] = None) -> "FoldPCAEncoder":
        resolved = validate_path_access(path, stage=stage, mode="rb", repo_root=repo_root)
        data = np.load(resolved, allow_pickle=False)
        scalars = data["scalars"]
        return cls(
            train_axis_genes=tuple(str(x) for x in data["train_axis_genes"].tolist()),
            train_axis_sha256=str(data["train_axis_sha256"][0]),
            hvg_genes=tuple(str(x) for x in data["hvg_genes"].tolist()),
            mean=data["mean"],
            std=data["std"],
            components=data["components"],
            explained_variance=data["explained_variance"],
            n_train_cells=int(scalars[0]),
            min_coverage=float(scalars[1]),
            min_sigma_min=float(scalars[2]),
            ridge_lambda=float(scalars[3]),
        )

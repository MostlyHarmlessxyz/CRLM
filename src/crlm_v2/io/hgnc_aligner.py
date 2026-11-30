"""HGNC canonical symbol alignment and exact duplicate-gene merging.

Strict scale-preserving rules (V2.7 Part 02 §2.2):
- Raw integer UMI libraries (`raw_counts`): sum integer counts exactly across duplicate
  canonical symbols; preserve exact integer dtype.
- Continuous log1p(CP10k) libraries (`log1p_cp10k`, e.g. GSE164522): transform sparse
  nonzero values via `np.expm1` to linear CP10k (float64), verify per-cell linear totals
  are ~10,000, sum duplicates linearly via sparse matrix multiplication, and NEVER
  fabricate integer UMI counts via `round(expm1)`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.io.readers import RawLibraryData, _audit_external_path_before_c_open


@dataclass
class AlignedLibraryData:
    """Single physical library aligned to unique sorted canonical HGNC gene symbols."""

    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    library_uid: str
    barcodes: np.ndarray
    genes: np.ndarray  # unique sorted canonical symbols (1D str)
    matrix: sp.csr_matrix  # (n_cells, n_genes); int32/int64 for raw_counts, float64 for linear_cp10k
    value_scale: str  # "raw_counts" | "linear_cp10k"
    has_raw_library_features: bool
    source_format: str
    obs_metadata: Optional[pd.DataFrame] = None
    alignment_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.matrix.shape[1])


def _strip_ensembl_version(ensg: str) -> str:
    s = ensg.strip()
    if s.startswith("ENSG") and "." in s:
        return s.split(".", 1)[0]
    return s


def _split_symbol_list(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    for delim in ("|", ";", ","):
        if delim in s:
            return [tok.strip() for tok in s.split(delim) if tok.strip()]
    return [s]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HGNCAligner:
    """Deterministic HGNC symbol resolver supporting Ensembl IDs, approved, previous, and alias symbols."""

    def __init__(
        self,
        approved_symbols: set[str],
        ensembl_to_approved: Mapping[str, str],
        prev_to_approved: Mapping[str, str],
        alias_to_approved: Mapping[str, str],
        table_sha256: str = "in_memory",
    ) -> None:
        self.approved_symbols = set(approved_symbols)
        self.ensembl_to_approved = dict(ensembl_to_approved)
        self.prev_to_approved = dict(prev_to_approved)
        self.alias_to_approved = dict(alias_to_approved)
        self.table_sha256 = table_sha256

    @classmethod
    def from_parquet(cls, parquet_path: str | Path, stage: str = "M1_M2") -> "HGNCAligner":
        path = Path(parquet_path)
        if not path.is_file():
            raise FileNotFoundError(f"HGNC canonical table not found: {path}")
        _audit_external_path_before_c_open(path, stage=stage)
        sha = _file_sha256(path)
        df = pd.read_parquet(path)
        return cls.from_dataframe(df, table_sha256=sha)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, table_sha256: str = "in_memory") -> "HGNCAligner":
        cols = {c.lower(): c for c in df.columns}
        sym_col = (
            cols.get("approved_symbol")
            or cols.get("canonical_symbol")
            or cols.get("symbol")
            or cols.get("hgnc_symbol")
        )
        if sym_col is None:
            raise ValueError(
                f"HGNC table must contain an approved/canonical symbol column; got {list(df.columns)}"
            )

        ens_col = (
            cols.get("ensembl_gene_id")
            or cols.get("ensembl_id")
            or cols.get("ensembl")
            or cols.get("ensg_id")
        )
        prev_col = (
            cols.get("prev_symbol")
            or cols.get("prev_symbols")
            or cols.get("previous_symbol")
            or cols.get("previous_symbols")
        )
        alias_col = (
            cols.get("alias_symbol")
            or cols.get("alias_symbols")
            or cols.get("synonym")
            or cols.get("synonyms")
        )
        # Also support long-format (raw_symbol -> approved_symbol) tables
        raw_sym_col = cols.get("raw_symbol") or cols.get("input_symbol") or cols.get("old_symbol")

        approved_symbols: set[str] = set()
        ensembl_candidates: dict[str, set[str]] = {}
        prev_candidates: dict[str, set[str]] = {}
        alias_candidates: dict[str, set[str]] = {}

        for row in df.itertuples(index=False):
            row_dict = row._asdict()
            approved_raw = row_dict[sym_col]
            if approved_raw is None or (isinstance(approved_raw, float) and np.isnan(approved_raw)):
                continue
            approved = str(approved_raw).strip()
            if not approved:
                continue
            approved_symbols.add(approved)

            if ens_col is not None:
                ens_val = row_dict[ens_col]
                if ens_val is not None and not (isinstance(ens_val, float) and np.isnan(ens_val)):
                    ens_clean = _strip_ensembl_version(str(ens_val))
                    if ens_clean.startswith("ENSG"):
                        ensembl_candidates.setdefault(ens_clean, set()).add(approved)

            if prev_col is not None:
                for p in _split_symbol_list(row_dict[prev_col]):
                    if p != approved:
                        prev_candidates.setdefault(p, set()).add(approved)

            if alias_col is not None:
                for a in _split_symbol_list(row_dict[alias_col]):
                    if a != approved:
                        alias_candidates.setdefault(a, set()).add(approved)

            if raw_sym_col is not None:
                for r in _split_symbol_list(row_dict[raw_sym_col]):
                    if r != approved:
                        prev_candidates.setdefault(r, set()).add(approved)

        # Keep strictly unambiguous 1-to-1 mappings; approved symbols always win over aliases
        ensembl_to_approved = {
            k: next(iter(v)) for k, v in ensembl_candidates.items() if len(v) == 1
        }
        prev_to_approved = {
            k: next(iter(v))
            for k, v in prev_candidates.items()
            if len(v) == 1 and k not in approved_symbols
        }
        alias_to_approved = {
            k: next(iter(v))
            for k, v in alias_candidates.items()
            if len(v) == 1 and k not in approved_symbols and k not in prev_to_approved
        }
        return cls(
            approved_symbols=approved_symbols,
            ensembl_to_approved=ensembl_to_approved,
            prev_to_approved=prev_to_approved,
            alias_to_approved=alias_to_approved,
            table_sha256=table_sha256,
        )

    def resolve_feature(self, gene_id: str, gene_symbol: str) -> tuple[str, str]:
        """Resolve a single (gene_id, gene_symbol) to (canonical_symbol, resolution_source)."""
        gid = _strip_ensembl_version(str(gene_id))
        gsym = str(gene_symbol).strip()

        if gid.startswith("ENSG") and gid in self.ensembl_to_approved:
            return self.ensembl_to_approved[gid], "ensembl"
        if gsym in self.approved_symbols:
            return gsym, "approved"
        if gsym in self.prev_to_approved:
            return self.prev_to_approved[gsym], "prev_symbol"
        if gsym in self.alias_to_approved:
            return self.alias_to_approved[gsym], "alias_symbol"
        return (gsym if gsym else gid), "unmapped_passthrough"

    def resolve_features(
        self, gene_ids: Sequence[str], gene_symbols: Sequence[str]
    ) -> tuple[np.ndarray, dict[str, int]]:
        if len(gene_ids) != len(gene_symbols):
            raise ValueError("gene_ids and gene_symbols must have equal length")
        resolved = np.empty(len(gene_ids), dtype=object)
        counts = {
            "ensembl": 0,
            "approved": 0,
            "prev_symbol": 0,
            "alias_symbol": 0,
            "unmapped_passthrough": 0,
        }
        for i, (gid, gsym) in enumerate(zip(gene_ids, gene_symbols)):
            canon, src = self.resolve_feature(str(gid), str(gsym))
            resolved[i] = canon
            counts[src] += 1
        return resolved, counts


def align_library_to_hgnc(
    raw_lib: RawLibraryData,
    aligner: HGNCAligner,
    *,
    verify_cp10k_sum: bool = True,
    cp10k_target: float = 10000.0,
    cp10k_abs_tol: float = 150.0,
) -> AlignedLibraryData:
    """Align a single physical library to canonical HGNC symbols and merge duplicates exactly."""
    resolved, src_counts = aligner.resolve_features(raw_lib.gene_ids, raw_lib.gene_symbols)

    # Sort unique canonical symbols deterministically so output is invariant to raw column order
    unique_genes, inverse_idx, dup_counts = np.unique(
        resolved.astype(str), return_inverse=True, return_counts=True
    )
    n_raw = len(resolved)
    n_canon = len(unique_genes)
    n_dup_groups = int(np.sum(dup_counts > 1))
    n_dup_extra_cols = int(n_raw - n_canon)

    # Prepare scale-appropriate matrix before duplicate summation
    mat = raw_lib.matrix.tocsr()
    if mat.nnz > 0 and not np.all(np.isfinite(mat.data)):
        raise ValueError(
            f"Non-finite (NaN/Inf) entries detected in library {raw_lib.library_uid} "
            f"(value_scale={raw_lib.value_scale!r})"
        )

    linear_sum_stats: dict[str, Optional[float]] = {
        "linear_cp10k_sum_min": None,
        "linear_cp10k_sum_median": None,
        "linear_cp10k_sum_max": None,
    }

    if raw_lib.value_scale == "raw_counts":
        if mat.nnz > 0 and np.any(mat.data < 0):
            raise ValueError(f"Negative counts in {raw_lib.library_uid}")
        if mat.nnz > 0 and np.issubdtype(mat.data.dtype, np.floating):
            if not np.all(np.floor(mat.data) == mat.data):
                raise ValueError(f"Non-integer counts in raw_counts library {raw_lib.library_uid}")
        # Always accumulate raw integer duplicates in int64 to prevent int32 overflow wraparound
        work_mat = mat.astype(np.int64, copy=False).tocsr()
        out_scale = "raw_counts"
        g_dtype = np.int64
    elif raw_lib.value_scale == "log1p_cp10k":
        if mat.nnz > 0 and np.any(mat.data < 0):
            raise ValueError(f"Negative log1p_cp10k values in {raw_lib.library_uid}")
        # Sparse expm1: expm1(0) == 0 preserves exact sparsity; never round to integer!
        lin_data = np.expm1(mat.data.astype(np.float64, copy=False))
        if lin_data.size > 0 and not np.all(np.isfinite(lin_data)):
            raise ValueError(f"Non-finite values after expm1 in {raw_lib.library_uid}")
        work_mat = sp.csr_matrix(
            (lin_data, mat.indices.copy(), mat.indptr.copy()),
            shape=mat.shape,
            dtype=np.float64,
        )
        out_scale = "linear_cp10k"
        g_dtype = np.float64

        cell_sums = np.asarray(work_mat.sum(axis=1)).ravel()
        if not np.all(np.isfinite(cell_sums)):
            raise ValueError(f"Non-finite cell totals after expm1 in {raw_lib.library_uid}")
        nonempty = cell_sums > 0
        if np.any(nonempty):
            s_min = float(np.min(cell_sums[nonempty]))
            s_med = float(np.median(cell_sums[nonempty]))
            s_max = float(np.max(cell_sums[nonempty]))
            linear_sum_stats = {
                "linear_cp10k_sum_min": s_min,
                "linear_cp10k_sum_median": s_med,
                "linear_cp10k_sum_max": s_max,
            }
            if verify_cp10k_sum:
                max_dev = float(np.max(np.abs(cell_sums[nonempty] - cp10k_target)))
                if max_dev > cp10k_abs_tol:
                    raise ValueError(
                        f"Library {raw_lib.library_uid} expm1 linear sums deviate from "
                        f"{cp10k_target} (min={s_min:.2f}, median={s_med:.2f}, max={s_max:.2f}, "
                        f"tol={cp10k_abs_tol}); expected ln(1+CP10k)."
                    )
    elif raw_lib.value_scale == "linear_cp10k":
        if mat.nnz > 0 and np.any(mat.data < 0):
            raise ValueError(f"Negative linear_cp10k values in {raw_lib.library_uid}")
        work_mat = mat.astype(np.float64, copy=False).tocsr()
        out_scale = "linear_cp10k"
        g_dtype = np.float64
        cell_sums = np.asarray(work_mat.sum(axis=1)).ravel()
        if not np.all(np.isfinite(cell_sums)):
            raise ValueError(f"Non-finite cell totals in linear_cp10k library {raw_lib.library_uid}")
        nonempty = cell_sums > 0
        if np.any(nonempty):
            linear_sum_stats = {
                "linear_cp10k_sum_min": float(np.min(cell_sums[nonempty])),
                "linear_cp10k_sum_median": float(np.median(cell_sums[nonempty])),
                "linear_cp10k_sum_max": float(np.max(cell_sums[nonempty])),
            }
    else:
        raise ValueError(f"Unsupported value_scale: {raw_lib.value_scale!r}")

    # Sparse summation matrix G: (n_raw, n_canon) with 1 at (raw_col, canon_col)
    G = sp.csr_matrix(
        (np.ones(n_raw, dtype=g_dtype), (np.arange(n_raw, dtype=np.int32), inverse_idx.astype(np.int32))),
        shape=(n_raw, n_canon),
        dtype=g_dtype,
    )
    aligned_mat = (work_mat @ G).tocsr()
    aligned_mat.eliminate_zeros()
    aligned_mat.sort_indices()

    if out_scale == "raw_counts":
        # Safe downcast to int32 only when exact max fits without overflow; otherwise retain int64
        if aligned_mat.nnz == 0:
            aligned_mat = aligned_mat.astype(np.int32)
        elif int(aligned_mat.data.max()) <= np.iinfo(np.int32).max:
            aligned_mat = aligned_mat.astype(np.int32)

    stats = {
        "n_raw_features": n_raw,
        "n_aligned_genes": n_canon,
        "n_mapped_by_ensembl": src_counts["ensembl"],
        "n_kept_approved": src_counts["approved"],
        "n_mapped_by_prev": src_counts["prev_symbol"],
        "n_mapped_by_alias": src_counts["alias_symbol"],
        "n_unmapped_passthrough": src_counts["unmapped_passthrough"],
        "n_duplicate_groups_merged": n_dup_groups,
        "n_duplicate_extra_cols_summed": n_dup_extra_cols,
        "hgnc_table_sha256": aligner.table_sha256,
        **linear_sum_stats,
    }

    return AlignedLibraryData(
        cohort_id=raw_lib.cohort_id,
        donor_uid=raw_lib.donor_uid,
        tissue_type=raw_lib.tissue_type,
        lesion_uid=raw_lib.lesion_uid,
        library_uid=raw_lib.library_uid,
        barcodes=raw_lib.barcodes.copy(),
        genes=unique_genes.astype(object),
        matrix=aligned_mat,
        value_scale=out_scale,
        has_raw_library_features=raw_lib.has_raw_library_features,
        source_format=raw_lib.source_format,
        obs_metadata=raw_lib.obs_metadata,
        alignment_stats=stats,
    )

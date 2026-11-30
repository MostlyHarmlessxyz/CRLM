"""Unified read-only readers for all four physical scRNA-seq formats in CRLM V2.

Supported formats:
1. 10x MTX directory (standard or GEO-prefixed barcodes/features/matrix .tsv/.mtx[.gz])
2. 10x / Xenium HDF5 (.h5, CellRanger v3 /matrix and v2 genome groups)
3. Pooled CSV.gz / TXT.gz + cell metadata split back to physical `library_uid`
   (handles both dense continuous log1p_cp10k like GSE164522 and union zero-padded
   merged count matrices like GSE225857)
4. Backed H5AD (.h5ad opened in read-only backed="r" mode, sliced per physical library)
"""

from __future__ import annotations

import gzip
import io
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

from crlm_v2.infra.firewall import guarded_open, validate_path_access


@dataclass
class RawLibraryData:
    """Single physical capture library loaded in read-only canonical layout (cells x genes)."""

    cohort_id: str
    donor_uid: str
    tissue_type: str
    lesion_uid: str
    library_uid: str
    barcodes: np.ndarray
    gene_ids: np.ndarray
    gene_symbols: np.ndarray
    matrix: sp.csr_matrix
    value_scale: str  # "raw_counts" | "log1p_cp10k" | "linear_cp10k"
    has_raw_library_features: bool
    source_format: str  # "10x_mtx" | "10x_h5" | "pooled_csv" | "h5ad_backed"
    obs_metadata: Optional[pd.DataFrame] = None
    source_paths: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.value_scale not in {"raw_counts", "log1p_cp10k", "linear_cp10k"}:
            raise ValueError(f"Unsupported value_scale: {self.value_scale!r}")
        if not sp.isspmatrix_csr(self.matrix):
            self.matrix = self.matrix.tocsr()
        n_cells, n_genes = self.matrix.shape
        if len(self.barcodes) != n_cells:
            raise ValueError(
                f"Barcodes length ({len(self.barcodes)}) != matrix n_cells ({n_cells}) "
                f"for {self.library_uid}"
            )
        if len(self.gene_ids) != n_genes or len(self.gene_symbols) != n_genes:
            raise ValueError(
                f"Feature arrays ({len(self.gene_ids)}, {len(self.gene_symbols)}) != "
                f"matrix n_genes ({n_genes}) for {self.library_uid}"
            )
        if len(set(self.barcodes.tolist())) != n_cells:
            raise ValueError(f"Duplicate barcodes detected in library {self.library_uid}")


@contextmanager
def _guarded_open_file(
    path: Path,
    mode: str = "rb",
    stage: str = "M1_M2",
    *,
    compute_sha256: bool = True,
) -> Iterator[Any]:
    """Open a file strictly via crlm_v2.infra.firewall.guarded_open (no unguarded fallback)."""
    with guarded_open(path, mode=mode, stage=stage, compute_sha256=compute_sha256) as handle:
        yield handle


def _audit_external_path_before_c_open(
    path: Path, stage: str = "M1_M2", *, compute_sha256: bool = True
) -> None:
    """Enforce firewall path audit strictly before opening via C libraries (h5py / anndata / pyarrow)."""
    validate_path_access(path, stage=stage, mode="rb", compute_sha256=compute_sha256)


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    out = []
    for item in arr:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return np.asarray(out, dtype=object)


def _verify_and_cast_raw_counts(mat: sp.csr_matrix, library_uid: str) -> sp.csr_matrix:
    """Verify non-negative exact integer counts and cast to int32/int64 without rounding."""
    mat = mat.tocsr()
    if mat.nnz == 0:
        return sp.csr_matrix(mat.shape, dtype=np.int32)
    data = mat.data
    if np.any(data < 0):
        raise ValueError(f"Negative values encountered in raw_counts library {library_uid}")
    if np.issubdtype(data.dtype, np.floating):
        if not np.all(np.isfinite(data)):
            raise ValueError(f"Non-finite values in raw_counts library {library_uid}")
        if not np.all(np.floor(data) == data):
            raise ValueError(
                f"Non-integer float values encountered in raw_counts library {library_uid}; "
                "refusing to fabricate integer counts via rounding."
            )
    max_val = int(data.max())
    target_dtype = np.int32 if max_val <= np.iinfo(np.int32).max else np.int64
    return sp.csr_matrix(
        (data.astype(target_dtype, copy=False), mat.indices.copy(), mat.indptr.copy()),
        shape=mat.shape,
        dtype=target_dtype,
    )


def _find_single_file(directory: Path, patterns: Sequence[str], label: str) -> Path:
    matches: list[Path] = []
    for pat in patterns:
        matches.extend(sorted(directory.glob(pat)))
    # Deduplicate preserving order
    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) == 0:
        raise FileNotFoundError(
            f"Could not find {label} file in {directory} matching {patterns}"
        )
    if len(unique_matches) > 1:
        raise ValueError(
            f"Ambiguous {label} files in {directory}: {[p.name for p in unique_matches]}"
        )
    return unique_matches[0]


def _read_text_lines(path: Path, stage: str = "M1_M2") -> list[str]:
    with _guarded_open_file(path, mode="rb", stage=stage) as raw_fh:
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz:
                return [line.decode("utf-8").rstrip("\r\n") for line in gz]
        return [line.decode("utf-8").rstrip("\r\n") for line in raw_fh]


def read_10x_mtx_library(
    mtx_dir: str | Path,
    *,
    cohort_id: str,
    donor_uid: str,
    tissue_type: str,
    lesion_uid: str,
    library_uid: str,
    gene_expression_only: bool = True,
    has_raw_library_features: bool = True,
    stage: str = "M1_M2",
) -> RawLibraryData:
    """Read a single 10x Genomics MTX directory (standard or GEO-prefixed filenames)."""
    directory = Path(mtx_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"10x MTX directory does not exist: {directory}")

    barcodes_path = _find_single_file(
        directory,
        ("barcodes.tsv.gz", "*_barcodes.tsv.gz", "barcodes.tsv", "*_barcodes.tsv"),
        "barcodes",
    )
    features_path = _find_single_file(
        directory,
        (
            "features.tsv.gz",
            "*_features.tsv.gz",
            "genes.tsv.gz",
            "*_genes.tsv.gz",
            "features.tsv",
            "*_features.tsv",
            "genes.tsv",
            "*_genes.tsv",
        ),
        "features",
    )
    matrix_path = _find_single_file(
        directory,
        ("matrix.mtx.gz", "*_matrix.mtx.gz", "matrix.mtx", "*_matrix.mtx"),
        "matrix",
    )

    barcodes = np.asarray(
        [line.split("\t")[0].strip() for line in _read_text_lines(barcodes_path, stage=stage) if line.strip()],
        dtype=object,
    )

    feat_lines = [line.split("\t") for line in _read_text_lines(features_path, stage=stage) if line.strip()]
    gene_ids = np.asarray([parts[0].strip() for parts in feat_lines], dtype=object)
    gene_symbols = np.asarray(
        [parts[1].strip() if len(parts) >= 2 else parts[0].strip() for parts in feat_lines],
        dtype=object,
    )
    feature_types = (
        np.asarray([parts[2].strip() if len(parts) >= 3 else "Gene Expression" for parts in feat_lines], dtype=object)
        if feat_lines and len(feat_lines[0]) >= 3
        else None
    )

    with _guarded_open_file(matrix_path, mode="rb", stage=stage) as raw_fh:
        if matrix_path.suffix == ".gz":
            with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz:
                raw_mat = sio.mmread(gz, spmatrix=False)
        else:
            raw_mat = sio.mmread(raw_fh, spmatrix=False)

    if raw_mat.shape != (len(gene_ids), len(barcodes)):
        raise ValueError(
            f"MTX shape {raw_mat.shape} != (n_features={len(gene_ids)}, n_barcodes={len(barcodes)}) "
            f"in {matrix_path}"
        )

    # Convert (genes x cells) -> (cells x genes) CSR matrix
    mat = sp.csr_matrix(raw_mat.T)

    if gene_expression_only and feature_types is not None:
        keep_mask = feature_types == "Gene Expression"
        if not np.any(keep_mask):
            raise ValueError(
                f"gene_expression_only=True requested for {library_uid} ({features_path}), "
                f"but 0 'Gene Expression' features found (types={sorted(set(feature_types.tolist()))})."
            )
        if not np.all(keep_mask):
            keep_idx = np.flatnonzero(keep_mask)
            mat = mat[:, keep_idx].tocsr()
            gene_ids = gene_ids[keep_idx]
            gene_symbols = gene_symbols[keep_idx]

    mat = _verify_and_cast_raw_counts(mat, library_uid=library_uid)

    return RawLibraryData(
        cohort_id=cohort_id,
        donor_uid=donor_uid,
        tissue_type=tissue_type,
        lesion_uid=lesion_uid,
        library_uid=library_uid,
        barcodes=barcodes,
        gene_ids=gene_ids,
        gene_symbols=gene_symbols,
        matrix=mat,
        value_scale="raw_counts",
        has_raw_library_features=has_raw_library_features,
        source_format="10x_mtx",
        source_paths=(str(barcodes_path), str(features_path), str(matrix_path)),
    )


def read_10x_h5_library(
    h5_path: str | Path,
    *,
    cohort_id: str,
    donor_uid: str,
    tissue_type: str,
    lesion_uid: str,
    library_uid: str,
    gene_expression_only: bool = True,
    has_raw_library_features: bool = True,
    stage: str = "M1_M2",
) -> RawLibraryData:
    """Read a 10x CellRanger v2/v3 or Xenium .h5 feature-barcode matrix."""
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"10x/Xenium H5 file does not exist: {path}")

    _audit_external_path_before_c_open(path, stage=stage)

    with h5py.File(path, "r") as f:
        if "matrix" in f:
            grp = f["matrix"]
            data = grp["data"][:]
            indices = grp["indices"][:]
            indptr = grp["indptr"][:]
            shape = tuple(int(x) for x in grp["shape"][:])
            barcodes = _decode_str_array(grp["barcodes"][:])
            feat_grp = grp["features"]
            gene_ids = _decode_str_array(feat_grp["id"][:])
            gene_symbols = (
                _decode_str_array(feat_grp["name"][:])
                if "name" in feat_grp
                else gene_ids.copy()
            )
            feature_types = (
                _decode_str_array(feat_grp["feature_type"][:])
                if "feature_type" in feat_grp
                else None
            )
        else:
            # CellRanger v2 genome-keyed group
            top_keys = [k for k in f.keys() if isinstance(f[k], h5py.Group)]
            if len(top_keys) != 1:
                raise ValueError(f"Unsupported H5 layout in {path}; top groups={top_keys}")
            grp = f[top_keys[0]]
            data = grp["data"][:]
            indices = grp["indices"][:]
            indptr = grp["indptr"][:]
            shape = tuple(int(x) for x in grp["shape"][:])
            barcodes = _decode_str_array(grp["barcodes"][:])
            gene_ids = _decode_str_array(grp["genes"][:])
            gene_symbols = (
                _decode_str_array(grp["gene_names"][:])
                if "gene_names" in grp
                else gene_ids.copy()
            )
            feature_types = None

    # 10x H5 stores CSC (n_features x n_cells); transpose is O(1) CSR (n_cells x n_features)
    mat_csc = sp.csc_matrix((data, indices, indptr), shape=shape)
    mat = mat_csc.T.tocsr()

    if gene_expression_only and feature_types is not None:
        keep_mask = feature_types == "Gene Expression"
        if not np.any(keep_mask):
            raise ValueError(
                f"gene_expression_only=True requested for {library_uid} ({path}), "
                f"but 0 'Gene Expression' features found (types={sorted(set(feature_types.tolist()))})."
            )
        if not np.all(keep_mask):
            keep_idx = np.flatnonzero(keep_mask)
            mat = mat[:, keep_idx].tocsr()
            gene_ids = gene_ids[keep_idx]
            gene_symbols = gene_symbols[keep_idx]

    mat = _verify_and_cast_raw_counts(mat, library_uid=library_uid)

    return RawLibraryData(
        cohort_id=cohort_id,
        donor_uid=donor_uid,
        tissue_type=tissue_type,
        lesion_uid=lesion_uid,
        library_uid=library_uid,
        barcodes=barcodes,
        gene_ids=gene_ids,
        gene_symbols=gene_symbols,
        matrix=mat,
        value_scale="raw_counts",
        has_raw_library_features=has_raw_library_features,
        source_format="10x_h5",
        source_paths=(str(path),),
    )


def _match_header_barcodes(
    header_barcodes: Sequence[str],
    meta_barcodes: Sequence[str],
    allow_dot_hyphen_equiv: bool = True,
) -> tuple[dict[str, str], dict[str, int]]:
    """Map metadata barcodes to header column names and indices with strict 1-to-1 bijection check."""
    header_idx = {bc: i for i, bc in enumerate(header_barcodes)}
    if len(header_idx) != len(header_barcodes):
        raise ValueError("Duplicate cell barcodes detected in pooled expression matrix header")
    if len(set(meta_barcodes)) != len(meta_barcodes):
        raise ValueError("Duplicate cell barcodes detected in metadata passed to _match_header_barcodes")

    exact_hits = sum(1 for bc in meta_barcodes if bc in header_idx)
    if exact_hits == len(meta_barcodes):
        return ({bc: bc for bc in meta_barcodes}, header_idx)

    if not allow_dot_hyphen_equiv:
        missing = [bc for bc in meta_barcodes if bc not in header_idx][:5]
        raise KeyError(
            f"Metadata barcodes missing from expression header ({len(meta_barcodes) - exact_hits}): {missing}"
        )

    # Check exact R write.csv dot<->hyphen normalization with strict 1-to-1 injectivity
    norm_header: dict[str, str] = {}
    for hbc in header_barcodes:
        key = hbc.replace(".", "-")
        if key in norm_header:
            raise ValueError(f"Non-injective dot->hyphen header barcode collision on {key!r}")
        norm_header[key] = hbc

    meta_to_header: dict[str, str] = {}
    used_headers: dict[str, str] = {}
    unmatched_meta: list[str] = []

    # Pass 1: exact matches claim their header columns exclusively
    for mbc in meta_barcodes:
        if mbc in header_idx:
            meta_to_header[mbc] = mbc
            used_headers[mbc] = mbc
        else:
            unmatched_meta.append(mbc)

    # Pass 2: dot<->hyphen normalized matches MUST NOT collide with exact or sibling matches
    missing_bcs: list[str] = []
    for mbc in unmatched_meta:
        key = mbc.replace(".", "-")
        if key not in norm_header:
            missing_bcs.append(mbc)
            continue
        target_hbc = norm_header[key]
        if target_hbc in used_headers:
            raise ValueError(
                f"Ambiguous non-injective barcode collision: metadata barcodes "
                f"{used_headers[target_hbc]!r} and {mbc!r} both map to header column {target_hbc!r}."
            )
        meta_to_header[mbc] = target_hbc
        used_headers[target_hbc] = mbc

    if missing_bcs:
        raise KeyError(
            f"{len(missing_bcs)} metadata barcodes could not be matched to expression header "
            f"(examples: {missing_bcs[:5]})"
        )
    if len(set(meta_to_header.values())) != len(meta_barcodes):
        raise ValueError("Barcode matching violated 1-to-1 injectivity")
    return meta_to_header, header_idx


def read_pooled_delimited_libraries(
    expr_path: str | Path,
    cell_metadata: pd.DataFrame,
    *,
    barcode_col: str = "barcode",
    cohort_col: str = "cohort_id",
    donor_col: str = "donor_uid",
    tissue_col: str = "tissue_type",
    lesion_col: str = "lesion_uid",
    library_col: str = "library_uid",
    value_scale: str = "log1p_cp10k",
    has_raw_library_features: bool = False,
    orientation: str = "genes_by_cells",
    sep: Optional[str] = None,
    chunk_size: int = 512,
    allow_dot_hyphen_equiv: bool = True,
    stage: str = "M1_M2",
) -> dict[str, RawLibraryData]:
    """Stream-read a pooled CSV/TSV[.gz] expression table and split into physical libraries.

    For large dense continuous matrices (e.g. GSE164522 ~58k cells x 24k genes), streams in
    gene chunks via pandas C engine and accumulates per-library sparse matrices so peak RAM
    remains modest while preserving full float64 precision.
    """
    path = Path(expr_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pooled expression file does not exist: {path}")
    if orientation not in {"genes_by_cells", "cells_by_genes"}:
        raise ValueError(f"Unsupported orientation: {orientation!r}")

    required_cols = [barcode_col, cohort_col, donor_col, tissue_col, lesion_col, library_col]
    missing_cols = [c for c in required_cols if c not in cell_metadata.columns]
    if missing_cols:
        raise ValueError(f"cell_metadata missing required columns: {missing_cols}")

    meta = cell_metadata.copy()
    meta[barcode_col] = meta[barcode_col].astype(str)
    if meta[barcode_col].duplicated().any():
        raise ValueError("Duplicate barcodes in cell_metadata passed to read_pooled_delimited_libraries")

    if sep is None:
        name_lower = path.name.lower()
        if ".tsv" in name_lower or ".txt" in name_lower:
            sep = "\t"
        else:
            sep = ","

    # Inspect header via guarded_open first (full SHA-256 is logged on the streaming read below)
    with _guarded_open_file(path, mode="rb", stage=stage, compute_sha256=False) as raw_fh:
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz:
                header_line = gz.readline().decode("utf-8").rstrip("\r\n")
        else:
            header_line = raw_fh.readline().decode("utf-8").rstrip("\r\n")

    raw_cols = [tok.strip().strip('"').strip("'") for tok in header_line.split(sep)]
    if len(raw_cols) < 2:
        raise ValueError(f"Failed to parse header with sep={sep!r} from {path}")

    if orientation == "genes_by_cells":
        return _read_pooled_genes_by_cells(
            path=path,
            header_barcodes=raw_cols[1:],
            meta=meta,
            barcode_col=barcode_col,
            cohort_col=cohort_col,
            donor_col=donor_col,
            tissue_col=tissue_col,
            lesion_col=lesion_col,
            library_col=library_col,
            value_scale=value_scale,
            has_raw_library_features=has_raw_library_features,
            sep=sep,
            chunk_size=chunk_size,
            allow_dot_hyphen_equiv=allow_dot_hyphen_equiv,
            stage=stage,
        )

    return _read_pooled_cells_by_genes(
        path=path,
        gene_names=raw_cols[1:],
        meta=meta,
        barcode_col=barcode_col,
        cohort_col=cohort_col,
        donor_col=donor_col,
        tissue_col=tissue_col,
        lesion_col=lesion_col,
        library_col=library_col,
        value_scale=value_scale,
        has_raw_library_features=has_raw_library_features,
        sep=sep,
        chunk_size=chunk_size,
        allow_dot_hyphen_equiv=allow_dot_hyphen_equiv,
        stage=stage,
    )


def _read_pooled_genes_by_cells(
    *,
    path: Path,
    header_barcodes: Sequence[str],
    meta: pd.DataFrame,
    barcode_col: str,
    cohort_col: str,
    donor_col: str,
    tissue_col: str,
    lesion_col: str,
    library_col: str,
    value_scale: str,
    has_raw_library_features: bool,
    sep: str,
    chunk_size: int,
    allow_dot_hyphen_equiv: bool,
    stage: str,
) -> dict[str, RawLibraryData]:
    meta_barcodes = meta[barcode_col].tolist()
    meta_to_header, header_idx = _match_header_barcodes(
        header_barcodes, meta_barcodes, allow_dot_hyphen_equiv=allow_dot_hyphen_equiv
    )

    # Group cells by physical library_uid deterministically
    lib_groups: dict[str, dict[str, Any]] = {}
    all_needed_col_positions: list[int] = []
    for lib_uid, grp in meta.groupby(library_col, sort=True):
        lib_uid_str = str(lib_uid)
        bcs = grp[barcode_col].astype(str).to_numpy(dtype=object)
        hdr_pos = np.asarray([header_idx[meta_to_header[bc]] for bc in bcs], dtype=np.int64)
        first = grp.iloc[0]
        lib_groups[lib_uid_str] = {
            "cohort_id": str(first[cohort_col]),
            "donor_uid": str(first[donor_col]),
            "tissue_type": str(first[tissue_col]),
            "lesion_uid": str(first[lesion_col]),
            "barcodes": bcs,
            "hdr_pos": hdr_pos,
            "obs_metadata": grp.reset_index(drop=True),
            "row_chunks": [],
            "col_chunks": [],
            "val_chunks": [],
        }
        all_needed_col_positions.extend(hdr_pos.tolist())

    # If metadata selects a strict subset of columns, usecols speeds up CSV parsing significantly
    n_header_cells = len(header_barcodes)
    unique_needed = sorted(set(all_needed_col_positions))
    use_subset_cols = len(unique_needed) < n_header_cells

    if use_subset_cols:
        # Column 0 is gene name; cell columns are 1 + pos
        usecols = [0] + [1 + p for p in unique_needed]
        pos_remap = {orig_p: new_p for new_p, orig_p in enumerate(unique_needed)}
        for info in lib_groups.values():
            info["local_pos"] = np.asarray([pos_remap[p] for p in info["hdr_pos"]], dtype=np.int64)
    else:
        usecols = None
        for info in lib_groups.values():
            info["local_pos"] = info["hdr_pos"]

    val_dtype = np.float64
    gene_names: list[str] = []
    gene_offset = 0

    with _guarded_open_file(path, mode="rb", stage=stage) as raw_fh:
        compression = "gzip" if path.suffix == ".gz" else None
        reader = pd.read_csv(
            raw_fh,
            sep=sep,
            compression=compression,
            header=0,
            index_col=0,
            usecols=usecols,
            chunksize=chunk_size,
            engine="c",
            low_memory=False,
        )
        for chunk in reader:
            chunk_genes = [str(g).strip() for g in chunk.index.tolist()]
            gene_names.extend(chunk_genes)
            arr = chunk.to_numpy(dtype=val_dtype, copy=False)
            n_chunk_genes = arr.shape[0]
            for info in lib_groups.values():
                sub = arr[:, info["local_pos"]]  # shape (n_chunk_genes, n_lib_cells)
                nz_g, nz_c = np.nonzero(sub)
                if nz_g.size > 0:
                    info["row_chunks"].append(nz_c.astype(np.int32, copy=False))
                    info["col_chunks"].append((nz_g + gene_offset).astype(np.int32, copy=False))
                    info["val_chunks"].append(sub[nz_g, nz_c].astype(val_dtype, copy=True))
            gene_offset += n_chunk_genes

    n_genes = len(gene_names)
    gene_arr = np.asarray(gene_names, dtype=object)

    results: dict[str, RawLibraryData] = {}
    for lib_uid, info in lib_groups.items():
        n_cells = len(info["barcodes"])
        if info["val_chunks"]:
            rows = np.concatenate(info["row_chunks"])
            cols = np.concatenate(info["col_chunks"])
            vals = np.concatenate(info["val_chunks"])
            mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_cells, n_genes)).tocsr()
        else:
            mat = sp.csr_matrix((n_cells, n_genes), dtype=val_dtype)

        if value_scale == "raw_counts":
            mat = _verify_and_cast_raw_counts(mat, library_uid=lib_uid)

        results[lib_uid] = RawLibraryData(
            cohort_id=info["cohort_id"],
            donor_uid=info["donor_uid"],
            tissue_type=info["tissue_type"],
            lesion_uid=info["lesion_uid"],
            library_uid=lib_uid,
            barcodes=info["barcodes"],
            gene_ids=gene_arr.copy(),
            gene_symbols=gene_arr.copy(),
            matrix=mat,
            value_scale=value_scale,
            has_raw_library_features=has_raw_library_features,
            source_format="pooled_csv",
            obs_metadata=info["obs_metadata"],
            source_paths=(str(path),),
        )
    return results


def _read_pooled_cells_by_genes(
    *,
    path: Path,
    gene_names: Sequence[str],
    meta: pd.DataFrame,
    barcode_col: str,
    cohort_col: str,
    donor_col: str,
    tissue_col: str,
    lesion_col: str,
    library_col: str,
    value_scale: str,
    has_raw_library_features: bool,
    sep: str,
    chunk_size: int,
    allow_dot_hyphen_equiv: bool,
    stage: str,
) -> dict[str, RawLibraryData]:
    # Build injective lookups from exact and normalized barcode -> metadata row
    meta_by_exact: dict[str, Any] = {}
    meta_by_norm: dict[str, Any] = {}
    for _, r in meta.iterrows():
        bc_raw = str(r[barcode_col])
        meta_by_exact[bc_raw] = r
        if allow_dot_hyphen_equiv:
            norm_k = bc_raw.replace(".", "-")
            if norm_k in meta_by_norm:
                raise ValueError(
                    f"Ambiguous non-injective metadata barcode collision under dot<->hyphen "
                    f"normalization: {str(meta_by_norm[norm_k][barcode_col])!r} and {bc_raw!r}"
                )
            meta_by_norm[norm_k] = r
    seen_matched_meta_bcs: set[str] = set()

    lib_buffers: dict[str, dict[str, Any]] = {}
    for lib_uid, grp in meta.groupby(library_col, sort=True):
        first = grp.iloc[0]
        lib_buffers[str(lib_uid)] = {
            "cohort_id": str(first[cohort_col]),
            "donor_uid": str(first[donor_col]),
            "tissue_type": str(first[tissue_col]),
            "lesion_uid": str(first[lesion_col]),
            "expected_barcodes": set(grp[barcode_col].astype(str).tolist()),
            "obs_metadata": grp.reset_index(drop=True),
            "barcodes": [],
            "rows": [],
            "cols": [],
            "vals": [],
        }

    n_genes = len(gene_names)
    gene_arr = np.asarray([str(g).strip() for g in gene_names], dtype=object)

    with _guarded_open_file(path, mode="rb", stage=stage) as raw_fh:
        compression = "gzip" if path.suffix == ".gz" else None
        reader = pd.read_csv(
            raw_fh,
            sep=sep,
            compression=compression,
            header=0,
            index_col=0,
            chunksize=chunk_size,
            engine="c",
            low_memory=False,
        )
        for chunk in reader:
            arr = chunk.to_numpy(dtype=np.float64, copy=False)
            for row_i, raw_bc in enumerate(chunk.index):
                bc_str = str(raw_bc).strip()
                mrow = meta_by_exact.get(bc_str)
                if mrow is None and allow_dot_hyphen_equiv:
                    mrow = meta_by_norm.get(bc_str.replace(".", "-"))
                if mrow is None:
                    continue
                matched_bc = str(mrow[barcode_col])
                if matched_bc in seen_matched_meta_bcs:
                    raise ValueError(
                        f"Duplicate cell match in {path}: multiple rows resolved to metadata barcode {matched_bc!r}"
                    )
                seen_matched_meta_bcs.add(matched_bc)
                lib_uid = str(mrow[library_col])
                buf = lib_buffers[lib_uid]
                local_row = len(buf["barcodes"])
                buf["barcodes"].append(matched_bc)
                nz_cols = np.flatnonzero(arr[row_i])
                if nz_cols.size > 0:
                    buf["rows"].append(np.full(nz_cols.size, local_row, dtype=np.int32))
                    buf["cols"].append(nz_cols.astype(np.int32, copy=False))
                    buf["vals"].append(arr[row_i, nz_cols].astype(np.float64, copy=True))

    results: dict[str, RawLibraryData] = {}
    for lib_uid, buf in lib_buffers.items():
        if len(buf["barcodes"]) != len(buf["expected_barcodes"]):
            missing = sorted(buf["expected_barcodes"] - set(buf["barcodes"]))[:5]
            raise KeyError(
                f"Library {lib_uid} missing {len(buf['expected_barcodes']) - len(buf['barcodes'])} "
                f"barcodes in {path} (examples: {missing})"
            )
        n_cells = len(buf["barcodes"])
        if buf["vals"]:
            rows = np.concatenate(buf["rows"])
            cols = np.concatenate(buf["cols"])
            vals = np.concatenate(buf["vals"])
            mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_cells, n_genes)).tocsr()
        else:
            mat = sp.csr_matrix((n_cells, n_genes), dtype=np.float64)

        if value_scale == "raw_counts":
            mat = _verify_and_cast_raw_counts(mat, library_uid=lib_uid)

        # Reindex obs_metadata to match loaded barcode order
        obs_df = (
            buf["obs_metadata"]
            .set_index(barcode_col)
            .loc[buf["barcodes"]]
            .reset_index()
        )
        results[lib_uid] = RawLibraryData(
            cohort_id=buf["cohort_id"],
            donor_uid=buf["donor_uid"],
            tissue_type=buf["tissue_type"],
            lesion_uid=buf["lesion_uid"],
            library_uid=lib_uid,
            barcodes=np.asarray(buf["barcodes"], dtype=object),
            gene_ids=gene_arr.copy(),
            gene_symbols=gene_arr.copy(),
            matrix=mat,
            value_scale=value_scale,
            has_raw_library_features=has_raw_library_features,
            source_format="pooled_csv",
            obs_metadata=obs_df,
            source_paths=(str(path),),
        )
    return results


def read_h5ad_backed_libraries(
    h5ad_path: str | Path,
    *,
    cohort_id: str,
    donor_col: str,
    tissue_col: str,
    library_col: str,
    lesion_col: Optional[str] = None,
    tissue_map: Optional[Mapping[str, str]] = None,
    obs_filter: Optional[Callable[[pd.DataFrame], pd.Series | np.ndarray]] = None,
    matrix_source: str = "X",  # "X" | "raw" | "layer:<layer_name>"
    gene_id_col: Optional[str] = None,
    gene_symbol_col: Optional[str] = None,
    value_scale: str = "raw_counts",
    has_raw_library_features: bool = True,
    stage: str = "M1_M2",
) -> Iterator[RawLibraryData]:
    """Read an .h5ad file in backed='r' mode and yield one physical library at a time."""
    import anndata as ad  # local import to keep core reader lightweight

    path = Path(h5ad_path)
    if not path.is_file():
        raise FileNotFoundError(f"H5AD file does not exist: {path}")

    _audit_external_path_before_c_open(path, stage=stage)
    adata = ad.read_h5ad(path, backed="r")
    try:
        obs = adata.obs.copy()
        if obs_filter is not None:
            keep = np.asarray(obs_filter(obs), dtype=bool)
        else:
            keep = np.ones(len(obs), dtype=bool)

        keep_positions = np.flatnonzero(keep)
        obs_sub = obs.iloc[keep_positions].copy()
        obs_sub["_orig_barcode"] = obs.index[keep_positions].astype(str).to_numpy()
        obs_sub["_orig_pos"] = keep_positions

        if matrix_source == "raw":
            if adata.raw is None:
                raise ValueError(f"matrix_source='raw' requested but adata.raw is None in {path}")
            var_df = adata.raw.var
            source_mat = adata.raw.X
        elif matrix_source.startswith("layer:"):
            layer_name = matrix_source.split(":", 1)[1]
            if layer_name not in adata.layers:
                raise KeyError(f"Layer {layer_name!r} not found in {path}; available={list(adata.layers.keys())}")
            var_df = adata.var
            source_mat = adata.layers[layer_name]
        elif matrix_source == "X":
            var_df = adata.var
            source_mat = adata.X
        else:
            raise ValueError(f"Unsupported matrix_source: {matrix_source!r}")

        if gene_id_col and gene_id_col in var_df.columns:
            gene_ids = var_df[gene_id_col].astype(str).to_numpy(dtype=object)
        else:
            gene_ids = var_df.index.astype(str).to_numpy(dtype=object)

        if gene_symbol_col and gene_symbol_col in var_df.columns:
            gene_symbols = var_df[gene_symbol_col].astype(str).to_numpy(dtype=object)
        else:
            gene_symbols = var_df.index.astype(str).to_numpy(dtype=object)

        l_col = lesion_col or library_col
        for lib_key, grp in obs_sub.groupby(library_col, sort=True, observed=True):
            row_idx = np.sort(grp["_orig_pos"].to_numpy(dtype=np.int64))
            grp_ordered = grp.set_index("_orig_pos").loc[row_idx]
            first = grp_ordered.iloc[0]

            raw_tissue = str(first[tissue_col])
            tissue_type = tissue_map.get(raw_tissue, raw_tissue) if tissue_map is not None else raw_tissue
            donor_raw = str(first[donor_col])
            donor_uid = donor_raw if "::" in donor_raw else f"{cohort_id}::{donor_raw}"
            lib_raw = str(lib_key)
            library_uid = lib_raw if "::" in lib_raw else f"{cohort_id}::{lib_raw}"
            lesion_raw = str(first[l_col])
            lesion_uid = lesion_raw if "::" in lesion_raw else f"{cohort_id}::{donor_raw}::{tissue_type}::{lesion_raw}"

            sub_x = source_mat[row_idx, :]
            if sp.issparse(sub_x):
                mat = sub_x.tocsr()
            else:
                mat = sp.csr_matrix(np.asarray(sub_x))

            if value_scale == "raw_counts":
                mat = _verify_and_cast_raw_counts(mat, library_uid=library_uid)
            else:
                mat = mat.astype(np.float64, copy=False).tocsr()

            barcodes = grp_ordered["_orig_barcode"].astype(str).to_numpy(dtype=object)
            clean_obs = grp_ordered.drop(columns=["_orig_barcode"]).reset_index(drop=True)
            clean_obs.index = pd.Index(barcodes, name="barcode")
            yield RawLibraryData(
                cohort_id=cohort_id,
                donor_uid=donor_uid,
                tissue_type=tissue_type,
                lesion_uid=lesion_uid,
                library_uid=library_uid,
                barcodes=barcodes,
                gene_ids=gene_ids.copy(),
                gene_symbols=gene_symbols.copy(),
                matrix=mat,
                value_scale=value_scale,
                has_raw_library_features=has_raw_library_features,
                source_format="h5ad_backed",
                obs_metadata=clean_obs,
                source_paths=(str(path),),
            )
    finally:
        adata.file.close()

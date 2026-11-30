"""Shared pytest fixtures for CRLM V2.7: synthetic MTX, H5, merged zero-padded TXT.gz, CSV.gz, and H5AD generators."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def make_synthetic_10x_mtx_dir() -> Callable[..., Path]:
    """Factory creating a valid 10x MTX directory (features.tsv.gz, barcodes.tsv.gz, matrix.mtx.gz)."""

    def _factory(
        target_dir: Path,
        genes: Sequence[str],
        barcodes: Sequence[str],
        counts_cells_by_genes: np.ndarray,
        *,
        ensembl_ids: Sequence[str] | None = None,
        prefix: str = "",
        feature_type: str = "Gene Expression",
    ) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(counts_cells_by_genes)
        assert arr.shape == (len(barcodes), len(genes)), (
            f"Expected shape {(len(barcodes), len(genes))}, got {arr.shape}"
        )
        ens = list(ensembl_ids) if ensembl_ids is not None else [f"ENSG{idx:011d}" for idx in range(1, len(genes) + 1)]

        with gzip.open(target_dir / f"{prefix}barcodes.tsv.gz", "wt", encoding="utf-8") as fh:
            for bc in barcodes:
                fh.write(f"{bc}\n")

        with gzip.open(target_dir / f"{prefix}features.tsv.gz", "wt", encoding="utf-8") as fh:
            for eid, g in zip(ens, genes):
                fh.write(f"{eid}\t{g}\t{feature_type}\n")

        # 10x MTX stores (n_genes, n_cells)
        coo = sp.coo_matrix(arr.T)
        mtx_plain = target_dir / f"{prefix}matrix.mtx"
        scipy.io.mmwrite(mtx_plain, coo)
        with open(mtx_plain, "rb") as src, gzip.open(target_dir / f"{prefix}matrix.mtx.gz", "wb") as dst:
            dst.write(src.read())
        mtx_plain.unlink()
        return target_dir

    return _factory


@pytest.fixture
def make_synthetic_h5_matrix() -> Callable[..., Path]:
    """Factory creating a valid 10x/Xenium-compatible CSC HDF5 feature-barcode matrix."""

    def _factory(
        h5_path: Path,
        genes: Sequence[str],
        barcodes: Sequence[str],
        counts_cells_by_genes: np.ndarray,
        *,
        ensembl_ids: Sequence[str] | None = None,
        feature_types: Sequence[str] | None = None,
    ) -> Path:
        h5_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(counts_cells_by_genes, dtype=np.int32)
        assert arr.shape == (len(barcodes), len(genes))
        # 10x HDF5 stores CSC matrix of shape (n_genes, n_cells)
        csc = sp.csc_matrix(arr.T, dtype=np.int32)
        ens = list(ensembl_ids) if ensembl_ids is not None else [f"ENSG{idx:011d}" for idx in range(1, len(genes) + 1)]
        ftypes = list(feature_types) if feature_types is not None else ["Gene Expression"] * len(genes)

        with h5py.File(h5_path, "w") as hf:
            grp = hf.create_group("matrix")
            grp.create_dataset("data", data=csc.data)
            grp.create_dataset("indices", data=csc.indices)
            grp.create_dataset("indptr", data=csc.indptr)
            grp.create_dataset("shape", data=np.array(csc.shape, dtype=np.int64))
            grp.create_dataset("barcodes", data=np.array([b.encode("utf-8") for b in barcodes]))
            fgrp = grp.create_group("features")
            fgrp.create_dataset("id", data=np.array([e.encode("utf-8") for e in ens]))
            fgrp.create_dataset("name", data=np.array([g.encode("utf-8") for g in genes]))
            fgrp.create_dataset("feature_type", data=np.array([ft.encode("utf-8") for ft in ftypes]))
        return h5_path

    return _factory


@pytest.fixture
def make_synthetic_union_zeropad_merged() -> Callable[..., Tuple[Path, Path]]:
    """Factory creating a merged union-zero-padded expression TXT.gz + cell metadata TXT.gz.

    Mirrors BD Rhapsody GSE225857 upstream merge: each library has its own measured gene list,
    and genes absent from library B are zero-padded across library B's columns in the merged matrix.
    """

    def _factory(
        out_dir: Path,
        library_tables: Mapping[str, Tuple[Sequence[str], Sequence[str], np.ndarray]],
        *,
        donor_map: Mapping[str, str] | None = None,
        tissue_map: Mapping[str, str] | None = None,
    ) -> Tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        union_genes = sorted({g for _, (genes, _, _) in library_tables.items() for g in genes})
        gene_to_idx = {g: i for i, g in enumerate(union_genes)}

        all_cols: List[str] = []
        meta_rows: List[Dict[str, str]] = []
        blocks: List[np.ndarray] = []

        for lib_id, (genes, barcodes, mat_cells_by_genes) in library_tables.items():
            mat = np.asarray(mat_cells_by_genes, dtype=np.int64)
            assert mat.shape == (len(barcodes), len(genes))
            padded = np.zeros((len(union_genes), len(barcodes)), dtype=np.int64)
            for local_j, g in enumerate(genes):
                padded[gene_to_idx[g], :] = mat[:, local_j]
            blocks.append(padded)
            for bc in barcodes:
                cell_id = f"{lib_id}_{bc}"
                all_cols.append(cell_id)
                meta_rows.append(
                    {
                        "cell_id": cell_id,
                        "library_uid": lib_id,
                        "donor_uid": donor_map[lib_id] if donor_map and lib_id in donor_map else lib_id,
                        "tissue_type": tissue_map[lib_id] if tissue_map and lib_id in tissue_map else "PT",
                    }
                )

        merged = np.concatenate(blocks, axis=1)
        expr_df = pd.DataFrame(merged, index=union_genes, columns=all_cols)
        expr_path = out_dir / "merged_union_zeropad_counts.txt.gz"
        expr_df.to_csv(expr_path, sep="\t", compression="gzip")

        meta_df = pd.DataFrame(meta_rows)
        meta_path = out_dir / "merged_cell_meta.txt.gz"
        meta_df.to_csv(meta_path, sep="\t", index=False, compression="gzip")
        return expr_path, meta_path

    return _factory


@pytest.fixture
def make_synthetic_dense_log1p_csv_gz() -> Callable[..., Tuple[Path, Path]]:
    """Factory creating continuous ln(1+CP10k) dense CSV.gz + metadata CSV.gz (mirroring GSE164522)."""

    def _factory(
        out_dir: Path,
        genes: Sequence[str],
        barcodes: Sequence[str],
        log1p_cp10k_cells_by_genes: np.ndarray,
        meta_rows: Sequence[Mapping[str, str]],
        *,
        expr_filename: str = "synthetic_PT_expression.csv.gz",
    ) -> Tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(log1p_cp10k_cells_by_genes, dtype=np.float32)
        assert arr.shape == (len(barcodes), len(genes))
        expr_df = pd.DataFrame(arr.T, index=list(genes), columns=list(barcodes))
        expr_path = out_dir / expr_filename
        expr_df.to_csv(expr_path, compression="gzip")

        meta_df = pd.DataFrame(list(meta_rows))
        meta_path = out_dir / "synthetic_metadata.csv.gz"
        meta_df.to_csv(meta_path, index=False, compression="gzip")
        return expr_path, meta_path

    return _factory


@pytest.fixture
def make_synthetic_h5ad() -> Callable[..., Path]:
    """Factory creating a genuine backed-readable AnnData .h5ad file."""

    def _factory(
        h5ad_path: Path,
        genes: Sequence[str],
        obs_df: pd.DataFrame,
        counts_cells_by_genes: np.ndarray,
    ) -> Path:
        h5ad_path.parent.mkdir(parents=True, exist_ok=True)
        x_csr = sp.csr_matrix(np.asarray(counts_cells_by_genes, dtype=np.float32))
        var_df = pd.DataFrame(index=pd.Index(list(genes), name="gene_symbol"))
        adata = ad.AnnData(X=x_csr, obs=obs_df.copy(), var=var_df)
        adata.write_h5ad(h5ad_path)
        return h5ad_path

    return _factory

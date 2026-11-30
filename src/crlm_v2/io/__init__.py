"""CRLM V2 I/O package: multi-format read-only loaders, HGNC aligner, and single-library masks."""

from crlm_v2.io.hgnc_aligner import (
    AlignedLibraryData,
    HGNCAligner,
    align_library_to_hgnc,
)
from crlm_v2.io.library_mask import (
    LibraryMask,
    compute_exploratory_header_mask,
    compute_library_mask,
    compute_mask_from_matrix,
)
from crlm_v2.io.readers import (
    RawLibraryData,
    read_10x_h5_library,
    read_10x_mtx_library,
    read_h5ad_backed_libraries,
    read_pooled_delimited_libraries,
)

__all__ = [
    "AlignedLibraryData",
    "HGNCAligner",
    "LibraryMask",
    "RawLibraryData",
    "align_library_to_hgnc",
    "compute_exploratory_header_mask",
    "compute_library_mask",
    "compute_mask_from_matrix",
    "read_10x_h5_library",
    "read_10x_mtx_library",
    "read_h5ad_backed_libraries",
    "read_pooled_delimited_libraries",
]

"""Single-library independent measurement mask m_g(b) in {0, 1}.

Anti-leakage & invariance contract (V2.7 Master Spec §1.1 item 2 & Part 02 §2.2):
- Computed STRICTLY from a single physical capture library `b`; NEVER consults any
  other library, patient, or cohort pool.
- Case A (`has_raw_library_features=True`, e.g., 10x MTX features.tsv.gz, single-library .h5,
  or fixed dense full table GSE164522):
    m_g(b) = 1 iff g is present in the library's raw feature list (post-HGNC alignment).
- Case B (`has_raw_library_features=False`, e.g., union zero-padded merged matrices like
  GSE225857 without raw per-library feature tables):
    sum_{c in b} x_{cg} > 0  => m_g(b) = 1 (MEASURED_DETECTED)
    sum_{c in b} x_{cg} == 0 => m_g(b) = 0 (UNKNOWN_ZERO_MASKED_OUT)
  This guarantees strict bitwise invariance of library `b` regardless of whether it is
  scored alone or merged with arbitrary additional libraries introducing zero-padded genes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import scipy.sparse as sp

from crlm_v2.io.hgnc_aligner import AlignedLibraryData


MASK_MODE_RAW_FEATURES = "raw_feature_list"
MASK_MODE_CONSERVATIVE_NONZERO = "conservative_nonzero_only"
MASK_MODE_EXPLORATORY_HEADER = "EXPLORATORY_ONLY_ASSUME_HEADER_MEASURED"


@dataclass(frozen=True)
class LibraryMask:
    """Immutable single-library measurement mask m_g(b)."""

    library_uid: str
    mask_mode: str
    measured_genes: frozenset[str]
    unknown_zero_genes: frozenset[str]
    n_header_genes: int
    n_measured_genes: int
    n_unknown_zero_masked: int
    mask_sha256: str

    def is_measured(self, gene: str) -> bool:
        return gene in self.measured_genes

    def measured_subset(self, genes: Iterable[str]) -> list[str]:
        return [g for g in genes if g in self.measured_genes]

    def to_bool_array(self, gene_axis: Sequence[str]) -> np.ndarray:
        mg = self.measured_genes
        return np.fromiter((g in mg for g in gene_axis), dtype=bool, count=len(gene_axis))

    def to_dict(self) -> dict[str, Any]:
        return {
            "library_uid": self.library_uid,
            "mask_mode": self.mask_mode,
            "n_header_genes": self.n_header_genes,
            "n_measured_genes": self.n_measured_genes,
            "n_unknown_zero_masked": self.n_unknown_zero_masked,
            "mask_sha256": self.mask_sha256,
            "measured_genes": sorted(self.measured_genes),
            "unknown_zero_genes": sorted(self.unknown_zero_genes),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "LibraryMask":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        measured = frozenset(payload["measured_genes"])
        unknown_zero = frozenset(payload.get("unknown_zero_genes", []))
        sha = _compute_measured_sha256(measured)
        if sha != payload["mask_sha256"]:
            raise ValueError(
                f"LibraryMask SHA-256 mismatch in {path}: expected {payload['mask_sha256']}, got {sha}"
            )
        return cls(
            library_uid=str(payload["library_uid"]),
            mask_mode=str(payload["mask_mode"]),
            measured_genes=measured,
            unknown_zero_genes=unknown_zero,
            n_header_genes=int(payload["n_header_genes"]),
            n_measured_genes=len(measured),
            n_unknown_zero_masked=len(unknown_zero),
            mask_sha256=sha,
        )


def _compute_measured_sha256(measured_genes: frozenset[str]) -> str:
    payload = "\n".join(sorted(measured_genes)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_mask_from_matrix(
    *,
    library_uid: str,
    genes: Sequence[str],
    matrix: sp.spmatrix | np.ndarray,
    has_raw_library_features: bool,
    allowed_gene_subset: set[str] | frozenset[str] | None = None,
) -> LibraryMask:
    """Compute single-library independent m_g(b) directly from a library's genes and matrix.

    If `allowed_gene_subset` is provided (e.g., GSE245552 symmetric 29,569 nuclear genes),
    only genes in `allowed_gene_subset` are eligible to be marked measured (`m_g(b) = 1`).
    """
    gene_list = [str(g) for g in genes]
    if len(set(gene_list)) != len(gene_list):
        raise ValueError(f"Duplicate gene names passed to compute_mask_from_matrix for {library_uid}")
    if matrix.shape[1] != len(gene_list):
        raise ValueError(
            f"matrix.shape[1] ({matrix.shape[1]}) != len(genes) ({len(gene_list)}) for {library_uid}"
        )

    if has_raw_library_features:
        if allowed_gene_subset is not None:
            measured = frozenset(g for g in gene_list if g in allowed_gene_subset)
        else:
            measured = frozenset(gene_list)
        unknown_zero: frozenset[str] = frozenset()
        mask_mode = MASK_MODE_RAW_FEATURES
    else:
        # Union zero-padded matrix without raw per-library features:
        # ANY gene with sum_{c in b} x_{cg} == 0 is conservatively masked out (m_g(b) = 0).
        if sp.issparse(matrix):
            gene_sums = np.asarray(matrix.sum(axis=0)).ravel()
        else:
            gene_sums = np.asarray(matrix, dtype=np.float64).sum(axis=0).ravel()

        measured_list: list[str] = []
        unknown_zero_list: list[str] = []
        for g, total in zip(gene_list, gene_sums):
            if allowed_gene_subset is not None and g not in allowed_gene_subset:
                continue
            if total > 0:
                measured_list.append(g)
            else:
                unknown_zero_list.append(g)
        measured = frozenset(measured_list)
        unknown_zero = frozenset(unknown_zero_list)
        mask_mode = MASK_MODE_CONSERVATIVE_NONZERO

    sha = _compute_measured_sha256(measured)
    return LibraryMask(
        library_uid=library_uid,
        mask_mode=mask_mode,
        measured_genes=measured,
        unknown_zero_genes=unknown_zero,
        n_header_genes=len(gene_list),
        n_measured_genes=len(measured),
        n_unknown_zero_masked=len(unknown_zero),
        mask_sha256=sha,
    )


def compute_library_mask(
    aligned_lib: AlignedLibraryData,
    *,
    allowed_gene_subset: set[str] | frozenset[str] | None = None,
) -> LibraryMask:
    """Primary single-library measurement mask constructor for AlignedLibraryData."""
    return compute_mask_from_matrix(
        library_uid=aligned_lib.library_uid,
        genes=aligned_lib.genes.tolist(),
        matrix=aligned_lib.matrix,
        has_raw_library_features=aligned_lib.has_raw_library_features,
        allowed_gene_subset=allowed_gene_subset,
    )


def compute_exploratory_header_mask(aligned_lib: AlignedLibraryData) -> LibraryMask:
    """Exploratory-only sensitivity mask assuming all header genes are measured.

    NEVER used in primary M2/M4/M5/M6 inference or Level-1 adjudication; only for
    supplementary sensitivity tables on union zero-padded cohorts.
    """
    gene_list = [str(g) for g in aligned_lib.genes.tolist()]
    measured = frozenset(gene_list)
    sha = _compute_measured_sha256(measured)
    return LibraryMask(
        library_uid=aligned_lib.library_uid,
        mask_mode=MASK_MODE_EXPLORATORY_HEADER,
        measured_genes=measured,
        unknown_zero_genes=frozenset(),
        n_header_genes=len(gene_list),
        n_measured_genes=len(measured),
        n_unknown_zero_masked=0,
        mask_sha256=sha,
    )

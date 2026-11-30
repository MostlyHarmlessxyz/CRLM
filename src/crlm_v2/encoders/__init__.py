"""CRLM V2.7 deterministic cell encoders and lazy mmap representation cache (M4)."""

from __future__ import annotations

from crlm_v2.encoders.fold_pca import (
    ABSTAIN_PCA_CONDITIONING,
    ABSTAIN_PCA_COVERAGE,
    EXCLUDED_TRAIN_AXIS_PREFIXES,
    PCA_MIN_COVERAGE_FRACTION,
    PCA_MIN_SIGMA_MIN,
    PCA_RIDGE_LAMBDA,
    BagExpressionInput,
    FoldPCAEncoder,
    PCABagTransformResult,
    compute_inner_fold_train_axis,
    is_excluded_train_axis_gene,
    normalize_bag_on_gene_axis,
)
from crlm_v2.encoders.lazy_mmap_cache import (
    LazyMmapEmbeddingCache,
    MmapSliceEntry,
    compute_representation_spec_sha,
)
from crlm_v2.encoders.scgpt_deterministic import (
    ABSTAIN_SCGPT_VOCAB_COVERAGE,
    SCGPT_MAX_GENE_TOKENS,
    SCGPT_MAX_SEQ_LEN,
    SCGPT_MIN_VOCAB_FRACTION,
    SCGPT_MIN_VOCAB_GENES,
    SCGPT_N_BINS,
    ScGPTDeterministicEncoder,
    ScGPTWholeHumanModel,
    compute_scgpt_12tuple_cache_id,
    deterministic_digitize,
    deterministic_truncate_genes,
)

__all__ = [
    "ABSTAIN_PCA_CONDITIONING",
    "ABSTAIN_PCA_COVERAGE",
    "ABSTAIN_SCGPT_VOCAB_COVERAGE",
    "BagExpressionInput",
    "EXCLUDED_TRAIN_AXIS_PREFIXES",
    "FoldPCAEncoder",
    "LazyMmapEmbeddingCache",
    "MmapSliceEntry",
    "PCABagTransformResult",
    "PCA_MIN_COVERAGE_FRACTION",
    "PCA_MIN_SIGMA_MIN",
    "PCA_RIDGE_LAMBDA",
    "SCGPT_MAX_GENE_TOKENS",
    "SCGPT_MAX_SEQ_LEN",
    "SCGPT_MIN_VOCAB_FRACTION",
    "SCGPT_MIN_VOCAB_GENES",
    "SCGPT_N_BINS",
    "ScGPTDeterministicEncoder",
    "ScGPTWholeHumanModel",
    "compute_inner_fold_train_axis",
    "compute_representation_spec_sha",
    "compute_scgpt_12tuple_cache_id",
    "deterministic_digitize",
    "deterministic_truncate_genes",
    "is_excluded_train_axis_gene",
    "normalize_bag_on_gene_axis",
]

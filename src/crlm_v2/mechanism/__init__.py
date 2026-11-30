"""CRLM V2.7 M7 Mechanism & Spatial Analysis Package.

Exports:
- Explicit G_gate background pathway enrichment (ORA + deterministic pre-ranked GSEA)
- Strict consistent-denominator frozen-family LIANA+ cell-cell communication
- GSE335552 Xenium H5 + cells.parquet.gz alignment, r!=s self-exclusion & 15um proxy mask spatial test
- Falsifiable wet-lab validation protocol generator
"""

from __future__ import annotations

from crlm_v2.mechanism.liana_frozen_family import (
    EXPLORATORY_ROLE_TAG,
    LR_MAIN_NE_INCOMPLETE_DENOM,
    LR_MAIN_NE_LOW_SUBPOP,
    LR_MAIN_NE_UNMEASURABLE_SUBPOP,
    LR_MAIN_NE_ZERO_DENOM,
    LR_MAIN_OK,
    FrozenLREvaluationBundle,
    evaluate_frozen_lr_family,
    load_frozen_lr_family_manifest,
    score_lr_axis_exploratory_single_lib_fallback,
)
from crlm_v2.mechanism.pathway_enrichment import (
    DEFAULT_GSEA_PERMUTATIONS,
    EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION,
    PathwayCollection,
    benjamini_hochberg_full_family,
    load_verified_gmt_collections,
    run_explicit_background_ora,
    run_explicit_background_preranked_gsea,
)
from crlm_v2.mechanism.wetlab_hypothesis_spec import (
    WetLabFalsificationProtocol,
    evaluate_organ_background_vitro_decision,
    generate_wetlab_falsification_protocols,
    save_wetlab_falsification_protocols,
)
from crlm_v2.mechanism.xenium_h5_spatial import (
    CELL_OCCUPANCY_PROXY_MASK_NAME,
    HEPATOCYTE_MARKERS,
    HEPATOCYTE_ROI_UNESTIMABLE,
    SPATIAL_PERM_DEFAULT_REPS,
    XeniumSlideData,
    XeniumSpatialAxisResult,
    XeniumHomotypicRingSummary,
    check_subpop_disjointness,
    compute_tile_occupancy_proxy_mask,
    load_aligned_xenium_slide,
    partition_xenium_measured_rois,
    run_xenium_spatial_axis_test,
    verify_gse335552_panel_contract,
)

__all__ = [
    "CELL_OCCUPANCY_PROXY_MASK_NAME",
    "DEFAULT_GSEA_PERMUTATIONS",
    "EVIDENCE_LAYER_DEV_BIOLOGICAL_ANNOTATION",
    "EXPLORATORY_ROLE_TAG",
    "FrozenLREvaluationBundle",
    "HEPATOCYTE_MARKERS",
    "HEPATOCYTE_ROI_UNESTIMABLE",
    "LR_MAIN_NE_INCOMPLETE_DENOM",
    "LR_MAIN_NE_LOW_SUBPOP",
    "LR_MAIN_NE_UNMEASURABLE_SUBPOP",
    "LR_MAIN_NE_ZERO_DENOM",
    "LR_MAIN_OK",
    "PathwayCollection",
    "SPATIAL_PERM_DEFAULT_REPS",
    "WetLabFalsificationProtocol",
    "XeniumHomotypicRingSummary",
    "XeniumSlideData",
    "XeniumSpatialAxisResult",
    "benjamini_hochberg_full_family",
    "check_subpop_disjointness",
    "compute_tile_occupancy_proxy_mask",
    "evaluate_frozen_lr_family",
    "evaluate_organ_background_vitro_decision",
    "generate_wetlab_falsification_protocols",
    "load_aligned_xenium_slide",
    "load_frozen_lr_family_manifest",
    "load_verified_gmt_collections",
    "partition_xenium_measured_rois",
    "run_explicit_background_ora",
    "run_explicit_background_preranked_gsea",
    "run_xenium_spatial_axis_test",
    "save_wetlab_falsification_protocols",
    "score_lr_axis_exploratory_single_lib_fallback",
    "verify_gse335552_panel_contract",
]

# CRLM V2.7 Final Programmatic Integrity & Scientific Summary Report (`M8`)

> Every numeric, threshold, boundary note, and categorical metric in this report is programmatically bound
> to its frozen upstream source artifact and SHA-256 digest in `final_metrics_key_value_ledger.json`.
> Any post-hoc manual edit, marker deletion, or tag swap triggers `verify_v2_integrity.py` failure.

## 1. Executive Provenance, Development Concentration & Freeze Summary

- **Configured Cohorts (`datasets_v2.yaml`)**: `9`<!-- @kv:config.n_cohorts -->
- **M5 Freeze Lock Stage**: `M5_FREEZE`<!-- @kv:m5.freeze_lock_stage -->
- **M5 Frozen Artifact Digests Locked**: `420`<!-- @kv:m5.n_frozen_artifacts -->
- **M5 Nominated Candidate Family Size (`M_cand`)**: `0`<!-- @kv:m5.m_cand -->
- **M5 Frozen L-R Family Size (`|F_LR|`)**: `0`<!-- @kv:m5.n_frozen_lr_axes -->
- **M0 External Feasibility Route**: `DUAL_SOURCE_FEASIBLE`<!-- @kv:m0.recommended_route -->
- **M0 Level-1 Structurally Reachable**: `true`<!-- @kv:m0.level1_structurally_reachable -->
- **M0 Ext-E1 Combined Max Tumor Pairs**: `9`<!-- @kv:m0.ext_e1_combined_n_pair_max -->
- **M0 Ext-E1 Combined Max Quartets**: `5`<!-- @kv:m0.ext_e1_combined_n_quartet_max -->
- **PaSCient Public Weight Availability**: `UNAVAILABLE_AUTHOR_GATED`<!-- @kv:m0.pascient_status -->
- **M1 Development Donors / Libraries**: `26`<!-- @kv:m1.n_dev_donors --> / `81`<!-- @kv:m1.n_dev_libraries -->
- **M1 Development Clinical Tumor Pairs / Quartets**: `23`<!-- @kv:m1.n_dev_tumor_pairs --> / `11`<!-- @kv:m1.n_dev_quartets_clinical -->
- **Development Four-Tissue Sampling & Historical Reference Concentration (`GSE164522` vs `ALL_DEV`)**: clinical four-tissue sampling quartet donors `10`<!-- @kv:config.gse164522_sampling_quartet_donors --> / `11`<!-- @kv:config.all_dev_sampling_quartet_donors -->, historical author-labeled myeloid at-least-fifty-cell reference quartets `5`<!-- @kv:config.gse164522_legacy_author_myeloid_quartets --> / `6`<!-- @kv:config.all_dev_legacy_author_myeloid_quartets -->.
- **M2 Current Frozen Kleene Gate Quartet Eligibility (`GSE164522_ONLY` vs `ALL_DEV`)**: `T_NK` quartets `10`<!-- @kv:m2.tnk.gse164522_n_quartet --> / `11`<!-- @kv:m2.tnk.all_dev_n_quartet --> (pairs `23`<!-- @kv:m2.tnk.all_dev_n_pair -->), `Myeloid` quartets `5`<!-- @kv:m2.myeloid.gse164522_n_quartet --> / `6`<!-- @kv:m2.myeloid.all_dev_n_quartet --> (pairs `19`<!-- @kv:m2.myeloid.all_dev_n_pair -->), `B_Plasma` quartets `9`<!-- @kv:m2.b_plasma.gse164522_n_quartet --> / `9`<!-- @kv:m2.b_plasma.all_dev_n_quartet --> (pairs `18`<!-- @kv:m2.b_plasma.all_dev_n_pair -->).
- **M3 Consensus Program Discovery**: total stable programs `14`<!-- @kv:m3.n_stable_programs_total -->, stable by lineage (`T_NK` `7`<!-- @kv:m3.stable.tnk -->, `Myeloid` `3`<!-- @kv:m3.stable.myeloid -->, `B_Plasma` `4`<!-- @kv:m3.stable.b_plasma -->), total bound programs `0`<!-- @kv:m3.n_bound_programs_total -->, bound by lineage (`T_NK` `0`<!-- @kv:m3.bound.tnk -->, `Myeloid` `0`<!-- @kv:m3.bound.myeloid -->, `B_Plasma` `0`<!-- @kv:m3.bound.b_plasma -->)
- **M3 Reference Housekeeping Panel Status**: `OK_HK200_AND_HK400`<!-- @kv:m3.hk_panel_status --> (selected reference panel genes `200`<!-- @kv:m3.n_hk200_genes -->)
- **M4 Tier-1 Outer-Fold Predictions**: `4824`<!-- @kv:m4.tier1_n_outer_predictions -->
- **M4 Tier-2 Combined Baseline Predictions**: `18705`<!-- @kv:m4.tier2_n_combined_predictions -->

## 2. External Confirmation, Decomposition & Mechanism Summary (`M6`–`M7`)

- **M6 External Adjudications Completed**: `0`<!-- @kv:m6.n_adjudications -->
- **M6 External Prediction Rows**: `5280`<!-- @kv:m6.n_external_prediction_rows -->
- **M6 Spatial Cohort `GSE335552` Strictly Excluded**: `true`<!-- @kv:m6.gse335552_strictly_excluded -->
- **M6 Branched Waterfall Rows (`table_03`)**: `0`<!-- @kv:m6.waterfall_n_rows -->
- **M6 Eight-Dimension Metric Rows**: `336`<!-- @kv:m6.eight_dim_n_rows -->
- **M6 Method Comparisons (`C1/C3`)**: `18`<!-- @kv:m6.n_c1_c3_comparisons -->
- **M6 Normal Specificity Comparisons (`C2`)**: `312`<!-- @kv:m6.n_c2_comparisons -->
- **M6 External Fine-Subpopulation State/Composition Decomposition Rows (`table_03`)**: `0`<!-- @kv:m6.subpop_decomp_n_rows -->
- **M7 Execution Stage Tag**: `M7_M8`<!-- @kv:m7.stage -->
- **M7 Pathway Explicit `G_gate` Background Size**: `18906`<!-- @kv:m7.pathway.explicit_background_size -->
- **M7 Pathway Evidence Layer**: `DEV_BIOLOGICAL_ANNOTATION`<!-- @kv:m7.pathway.evidence_layer -->
- **M7 ORA Significant (FDR < `0.0500`<!-- @kv:m7.pathway.fdr_threshold -->)**: `583`<!-- @kv:m7.pathway.n_ora_significant_fdr05 -->
- **M7 Pre-Ranked GSEA Significant (FDR < `0.0500`<!-- @kv:m7.pathway.fdr_threshold -->)**: `0`<!-- @kv:m7.pathway.n_gsea_significant_fdr05 -->
- **M7 Frozen-Family LIANA+ Status**: `EMPTY_FROZEN_LR_FAMILY`<!-- @kv:m7.liana.status -->
- **M7 LIANA+ Frozen Axes / Estimable / Significant (FDR < `0.0500`<!-- @kv:m7.liana.fdr_threshold -->)**: `0`<!-- @kv:m7.liana.n_frozen_axes --> / `0`<!-- @kv:m7.liana.n_estimable_axes --> / `0`<!-- @kv:m7.liana.n_significant_fdr05 -->
- **M7 LIANA+ Single-Library Fallback Prohibited in Main**: `true`<!-- @kv:m7.liana.single_lib_fallback_prohibited -->
- **M7 `GSE335552` Xenium Slides Loaded**: `4`<!-- @kv:m7.spatial.n_slides_loaded -->
- **M7 Disjoint Tile-Swap Slide-Axis Tests Executed**: `0`<!-- @kv:m7.spatial.n_disjoint_slide_axis_tests -->
- **M7 Disjoint Unique Axes Tested**: `0`<!-- @kv:m7.spatial.n_disjoint_unique_axes_tested -->
- **M7 Homotypic/Nested Descriptive Ring Rows (No Permutation)**: `0`<!-- @kv:m7.spatial.n_homotypic_ring_rows -->
- **M7 Occupancy Mask Designation**: `cell_occupancy_proxy_mask_15um`<!-- @kv:m7.spatial.proxy_mask_name --> (coarse grid cell-occupancy proxy support only; does not claim microscopic necrosis absence without co-registered histology)
- **M7 Hepatocyte Parenchyma Marker Audit (`ALB/ASGR1/TTR`)**: status `UNESTIMABLE_NO_MARKERS`<!-- @kv:m7.spatial.hepatocyte_roi_status --> (measured hepatocyte markers: `0`<!-- @kv:m7.spatial.n_hepatocyte_markers_measured -->)
- **M7 Adjacent Normal Liver (`M131N`) `EPCAM+` Cholangiocyte Disclosure**: active `true`<!-- @kv:m7.spatial.m131n_epcam_disclosure_flag --> — `Adjacent normal liver (M131N / NL) natively expresses EPCAM in normal cholangiocytes/biliary epithelium; EPCAM+_epithelial_enriched MUST NOT be interpreted as tumor epithelium.`<!-- @kv:m7.spatial.m131n_epcam_disclosure_note -->
- **M7 Falsifiable Wet-Lab Protocols Status**: `EMPTY_CANDIDATE_FAMILY_NO_PROTOCOLS`<!-- @kv:m7.wetlab.status -->
- **M7 Wet-Lab Protocols Generated**: `0`<!-- @kv:m7.wetlab.n_protocols_generated -->

## 3. Programmatic Tables & Figures Index

- `tables/table_01_cohort_contracts_and_m0_feasibility.csv`
- `tables/table_02_m4_dev_benchmark_summary.csv`
- `tables/table_03_m5_m6_candidate_adjudication_and_waterfall.csv`
- `tables/table_04_m6_method_comparisons_c1_c2_c3.csv`
- `tables/table_05_m7_mechanism_pathway_lr_spatial_summary.csv`
- `figures/fig_01_external_metrics_overview.png`
- `figures/fig_02_candidate_waterfall_and_mechanism.png`

## 4. Complete Machine-Verifiable Key-Value Binding Registry

| Key | Bound Value | Stage | Source Artifact | Source Locator | SHA-256 Prefix |
| --- | --- | --- | --- | --- | --- |
| `config.all_dev_legacy_author_myeloid_quartets` | `6`<!-- @kv:config.all_dev_legacy_author_myeloid_quartets --> | `M0` | `docs/v2_plan/00_master_specification.md` | `spec:all_dev_historical_author_myeloid_quartets` | `6e9f4004c168` |
| `config.all_dev_sampling_quartet_donors` | `11`<!-- @kv:config.all_dev_sampling_quartet_donors --> | `M0` | `configs/datasets_v2.yaml` | `yaml_sum:cohorts.GSE164522.clinical_ceilings.n_quartet_donors+cohorts.GSE245552.clinical_ceilings.n_quartet_donors` | `edd7c4cc0969` |
| `config.gse164522_legacy_author_myeloid_quartets` | `5`<!-- @kv:config.gse164522_legacy_author_myeloid_quartets --> | `M0` | `configs/datasets_v2.yaml` | `yaml:cohorts.GSE164522.clinical_ceilings.legacy_author_label_ge50_reference_only.quartets.Myeloid` | `edd7c4cc0969` |
| `config.gse164522_sampling_quartet_donors` | `10`<!-- @kv:config.gse164522_sampling_quartet_donors --> | `M0` | `configs/datasets_v2.yaml` | `yaml:cohorts.GSE164522.clinical_ceilings.n_quartet_donors` | `edd7c4cc0969` |
| `config.n_cohorts` | `9`<!-- @kv:config.n_cohorts --> | `M0` | `configs/datasets_v2.yaml` | `yaml_len:cohorts` | `edd7c4cc0969` |
| `m0.ext_e1_combined_n_pair_max` | `9`<!-- @kv:m0.ext_e1_combined_n_pair_max --> | `M0` | `artifacts/m0/external_feasibility_gate.json` | `json:gate_decision.verified_ceilings.ext_e1_combined_n_pair_max` | `f48b22de51d0` |
| `m0.ext_e1_combined_n_quartet_max` | `5`<!-- @kv:m0.ext_e1_combined_n_quartet_max --> | `M0` | `artifacts/m0/external_feasibility_gate.json` | `json:gate_decision.verified_ceilings.ext_e1_combined_n_quartet_max` | `f48b22de51d0` |
| `m0.level1_structurally_reachable` | `true`<!-- @kv:m0.level1_structurally_reachable --> | `M0` | `artifacts/m0/external_feasibility_gate.json` | `json:gate_decision.level1_structurally_reachable` | `f48b22de51d0` |
| `m0.pascient_status` | `UNAVAILABLE_AUTHOR_GATED`<!-- @kv:m0.pascient_status --> | `M0` | `artifacts/m0/pascient_availability.json` | `json:status` | `61b3c3e04dd4` |
| `m0.recommended_route` | `DUAL_SOURCE_FEASIBLE`<!-- @kv:m0.recommended_route --> | `M0` | `artifacts/m0/external_feasibility_gate.json` | `json:gate_decision.recommended_route` | `f48b22de51d0` |
| `m1.n_dev_donors` | `26`<!-- @kv:m1.n_dev_donors --> | `M1_M2` | `artifacts/m1/donor_splits.json` | `json:n_donors_total` | `8aaac88820eb` |
| `m1.n_dev_libraries` | `81`<!-- @kv:m1.n_dev_libraries --> | `M1_M2` | `artifacts/m1/donor_splits.json` | `json:n_libraries_total` | `8aaac88820eb` |
| `m1.n_dev_quartets_clinical` | `11`<!-- @kv:m1.n_dev_quartets_clinical --> | `M1_M2` | `artifacts/m1/donor_splits.json` | `json:sampling_counts_all_dev.n_Q` | `8aaac88820eb` |
| `m1.n_dev_tumor_pairs` | `23`<!-- @kv:m1.n_dev_tumor_pairs --> | `M1_M2` | `artifacts/m1/donor_splits.json` | `json:sampling_counts_all_dev.n_P_tum` | `8aaac88820eb` |
| `m2.b_plasma.all_dev_n_pair` | `18`<!-- @kv:m2.b_plasma.all_dev_n_pair --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=ALL_DEV&partition=all&lineage=B_Plasma:n_P_tum` | `fa958aa58cdf` |
| `m2.b_plasma.all_dev_n_quartet` | `9`<!-- @kv:m2.b_plasma.all_dev_n_quartet --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=ALL_DEV&partition=all&lineage=B_Plasma:n_Q` | `fa958aa58cdf` |
| `m2.b_plasma.gse164522_n_quartet` | `9`<!-- @kv:m2.b_plasma.gse164522_n_quartet --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=GSE164522_ONLY&partition=all&lineage=B_Plasma:n_Q` | `fa958aa58cdf` |
| `m2.myeloid.all_dev_n_pair` | `19`<!-- @kv:m2.myeloid.all_dev_n_pair --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=ALL_DEV&partition=all&lineage=Myeloid:n_P_tum` | `fa958aa58cdf` |
| `m2.myeloid.all_dev_n_quartet` | `6`<!-- @kv:m2.myeloid.all_dev_n_quartet --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=ALL_DEV&partition=all&lineage=Myeloid:n_Q` | `fa958aa58cdf` |
| `m2.myeloid.gse164522_n_quartet` | `5`<!-- @kv:m2.myeloid.gse164522_n_quartet --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=GSE164522_ONLY&partition=all&lineage=Myeloid:n_Q` | `fa958aa58cdf` |
| `m2.tnk.all_dev_n_pair` | `23`<!-- @kv:m2.tnk.all_dev_n_pair --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=ALL_DEV&partition=all&lineage=T_NK:n_P_tum` | `fa958aa58cdf` |
| `m2.tnk.all_dev_n_quartet` | `11`<!-- @kv:m2.tnk.all_dev_n_quartet --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=ALL_DEV&partition=all&lineage=T_NK:n_Q` | `fa958aa58cdf` |
| `m2.tnk.gse164522_n_quartet` | `10`<!-- @kv:m2.tnk.gse164522_n_quartet --> | `M1_M2` | `artifacts/m2/donor_pair_quartet_counts.csv` | `csv_lookup:protocol=GSE164522_ONLY&partition=all&lineage=T_NK:n_Q` | `fa958aa58cdf` |
| `m3.bound.b_plasma` | `0`<!-- @kv:m3.bound.b_plasma --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_bound_programs_by_lineage.B_Plasma` | `955c85c7216d` |
| `m3.bound.myeloid` | `0`<!-- @kv:m3.bound.myeloid --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_bound_programs_by_lineage.Myeloid` | `955c85c7216d` |
| `m3.bound.tnk` | `0`<!-- @kv:m3.bound.tnk --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_bound_programs_by_lineage.T_NK` | `955c85c7216d` |
| `m3.hk_panel_status` | `OK_HK200_AND_HK400`<!-- @kv:m3.hk_panel_status --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:hk_panel_status` | `955c85c7216d` |
| `m3.n_bound_programs_total` | `0`<!-- @kv:m3.n_bound_programs_total --> | `M3` | `artifacts/m3/m3_discovered_programs.json` | `json:n_bound_programs_total` | `0cbbd7d18f04` |
| `m3.n_hk200_genes` | `200`<!-- @kv:m3.n_hk200_genes --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_hk200_genes` | `955c85c7216d` |
| `m3.n_stable_programs_total` | `14`<!-- @kv:m3.n_stable_programs_total --> | `M3` | `artifacts/m3/m3_discovered_programs.json` | `json:n_stable_programs_total` | `0cbbd7d18f04` |
| `m3.stable.b_plasma` | `4`<!-- @kv:m3.stable.b_plasma --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_stable_programs_by_lineage.B_Plasma` | `955c85c7216d` |
| `m3.stable.myeloid` | `3`<!-- @kv:m3.stable.myeloid --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_stable_programs_by_lineage.Myeloid` | `955c85c7216d` |
| `m3.stable.tnk` | `7`<!-- @kv:m3.stable.tnk --> | `M3` | `artifacts/m3/m3_summary_report.json` | `json:n_stable_programs_by_lineage.T_NK` | `955c85c7216d` |
| `m4.tier1_n_outer_predictions` | `4824`<!-- @kv:m4.tier1_n_outer_predictions --> | `M4_TIER0_TIER1` | `artifacts/m4/tier1/tier1_summary_report.json` | `json:n_outer_prediction_rows` | `7d72690b6717` |
| `m4.tier2_n_combined_predictions` | `18705`<!-- @kv:m4.tier2_n_combined_predictions --> | `M4_TIER2` | `artifacts/m4/tier2/tier2_summary_report.json` | `json:n_combined_prediction_rows` | `5f9bed5efe47` |
| `m5.freeze_lock_stage` | `M5_FREEZE`<!-- @kv:m5.freeze_lock_stage --> | `M5_FREEZE` | `artifacts/m5/FREEZE_LOCK.json` | `json:stage` | `f32fa2bd7346` |
| `m5.m_cand` | `0`<!-- @kv:m5.m_cand --> | `M5_FREEZE` | `artifacts/m5/nominated_candidates.json` | `json_len:candidates` | `8603091c6e09` |
| `m5.n_frozen_artifacts` | `420`<!-- @kv:m5.n_frozen_artifacts --> | `M5_FREEZE` | `artifacts/m5/FREEZE_LOCK.json` | `json_len:frozen_artifact_sha256` | `f32fa2bd7346` |
| `m5.n_frozen_lr_axes` | `0`<!-- @kv:m5.n_frozen_lr_axes --> | `M5_FREEZE` | `artifacts/m5/frozen_lr_family.json` | `json_len:axes` | `b398c49dc8e9` |
| `m6.eight_dim_n_rows` | `336`<!-- @kv:m6.eight_dim_n_rows --> | `M6` | `artifacts/m6/m6_eight_dim_metrics.csv` | `csv_nrows` | `daa587919389` |
| `m6.gse335552_strictly_excluded` | `true`<!-- @kv:m6.gse335552_strictly_excluded --> | `M6` | `artifacts/m6/m6_summary_report.json` | `json:gse335552_strictly_excluded` | `d3694fc7dfc9` |
| `m6.n_adjudications` | `0`<!-- @kv:m6.n_adjudications --> | `M6` | `artifacts/m6/m6_summary_report.json` | `json:n_adjudications` | `d3694fc7dfc9` |
| `m6.n_c1_c3_comparisons` | `18`<!-- @kv:m6.n_c1_c3_comparisons --> | `M6` | `artifacts/m6/m6_c1_c3_comparisons.json` | `json_len:comparisons` | `02e3e9d5365a` |
| `m6.n_c2_comparisons` | `312`<!-- @kv:m6.n_c2_comparisons --> | `M6` | `artifacts/m6/m6_c2_normal_fp_comparisons.csv` | `csv_nrows` | `353839590d7e` |
| `m6.n_external_prediction_rows` | `5280`<!-- @kv:m6.n_external_prediction_rows --> | `M6` | `artifacts/m6/m6_summary_report.json` | `json:n_external_prediction_rows` | `d3694fc7dfc9` |
| `m6.subpop_decomp_n_rows` | `0`<!-- @kv:m6.subpop_decomp_n_rows --> | `M6` | `artifacts/m6/m6_external_subpop_decomposition.csv` | `csv_nrows` | `7f910a68c938` |
| `m6.waterfall_n_rows` | `0`<!-- @kv:m6.waterfall_n_rows --> | `M6` | `artifacts/m6/m6_branched_waterfall.csv` | `csv_nrows` | `60f0a8724804` |
| `m7.liana.fdr_threshold` | `0.0500`<!-- @kv:m7.liana.fdr_threshold --> | `M7_M8` | `artifacts/m7/m7_liana_frozen_family_summary.json` | `json:fdr_threshold` | `ba7606055d97` |
| `m7.liana.n_estimable_axes` | `0`<!-- @kv:m7.liana.n_estimable_axes --> | `M7_M8` | `artifacts/m7/m7_liana_frozen_family_summary.json` | `json:n_estimable_axes` | `ba7606055d97` |
| `m7.liana.n_frozen_axes` | `0`<!-- @kv:m7.liana.n_frozen_axes --> | `M7_M8` | `artifacts/m7/m7_liana_frozen_family_summary.json` | `json:n_frozen_axes` | `ba7606055d97` |
| `m7.liana.n_significant_fdr05` | `0`<!-- @kv:m7.liana.n_significant_fdr05 --> | `M7_M8` | `artifacts/m7/m7_liana_frozen_family_summary.json` | `json:n_significant_fdr05` | `ba7606055d97` |
| `m7.liana.single_lib_fallback_prohibited` | `true`<!-- @kv:m7.liana.single_lib_fallback_prohibited --> | `M7_M8` | `artifacts/m7/m7_liana_frozen_family_summary.json` | `json:single_lib_fallback_prohibited_in_main` | `ba7606055d97` |
| `m7.liana.status` | `EMPTY_FROZEN_LR_FAMILY`<!-- @kv:m7.liana.status --> | `M7_M8` | `artifacts/m7/m7_liana_frozen_family_summary.json` | `json:status` | `ba7606055d97` |
| `m7.pathway.evidence_layer` | `DEV_BIOLOGICAL_ANNOTATION`<!-- @kv:m7.pathway.evidence_layer --> | `M7_M8` | `artifacts/m7/m7_pathway_enrichment_summary.json` | `json:evidence_layer` | `0f703300229e` |
| `m7.pathway.explicit_background_size` | `18906`<!-- @kv:m7.pathway.explicit_background_size --> | `M7_M8` | `artifacts/m7/m7_pathway_enrichment_summary.json` | `json:explicit_background_size` | `0f703300229e` |
| `m7.pathway.fdr_threshold` | `0.0500`<!-- @kv:m7.pathway.fdr_threshold --> | `M7_M8` | `artifacts/m7/m7_pathway_enrichment_summary.json` | `json:fdr_threshold` | `0f703300229e` |
| `m7.pathway.n_gsea_significant_fdr05` | `0`<!-- @kv:m7.pathway.n_gsea_significant_fdr05 --> | `M7_M8` | `artifacts/m7/m7_pathway_enrichment_summary.json` | `json:n_gsea_significant_fdr05` | `0f703300229e` |
| `m7.pathway.n_ora_significant_fdr05` | `583`<!-- @kv:m7.pathway.n_ora_significant_fdr05 --> | `M7_M8` | `artifacts/m7/m7_pathway_enrichment_summary.json` | `json:n_ora_significant_fdr05` | `0f703300229e` |
| `m7.spatial.hepatocyte_roi_status` | `UNESTIMABLE_NO_MARKERS`<!-- @kv:m7.spatial.hepatocyte_roi_status --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:roi_partitions.GSM9815454_tumor1_M242T.hepatocyte_roi_status` | `6c8f92aa0179` |
| `m7.spatial.m131n_epcam_disclosure_flag` | `true`<!-- @kv:m7.spatial.m131n_epcam_disclosure_flag --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:roi_partitions.GSM9815457_AdjNormal_M131N.normal_cholangiocyte_epcam_disclosure` | `6c8f92aa0179` |
| `m7.spatial.m131n_epcam_disclosure_note` | `Adjacent normal liver (M131N / NL) natively expresses EPCAM in normal cholangiocytes/biliary epithelium; EPCAM+_epithelial_enriched MUST NOT be interpreted as tumor epithelium.`<!-- @kv:m7.spatial.m131n_epcam_disclosure_note --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:roi_partitions.GSM9815457_AdjNormal_M131N.disclosure_note` | `6c8f92aa0179` |
| `m7.spatial.n_disjoint_slide_axis_tests` | `0`<!-- @kv:m7.spatial.n_disjoint_slide_axis_tests --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:n_disjoint_slide_axis_tests` | `6c8f92aa0179` |
| `m7.spatial.n_disjoint_unique_axes_tested` | `0`<!-- @kv:m7.spatial.n_disjoint_unique_axes_tested --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:n_disjoint_unique_axes_tested` | `6c8f92aa0179` |
| `m7.spatial.n_hepatocyte_markers_measured` | `0`<!-- @kv:m7.spatial.n_hepatocyte_markers_measured --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:roi_partitions.GSM9815454_tumor1_M242T.n_hepatocyte_markers_measured` | `6c8f92aa0179` |
| `m7.spatial.n_homotypic_ring_rows` | `0`<!-- @kv:m7.spatial.n_homotypic_ring_rows --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:n_homotypic_ring_rows` | `6c8f92aa0179` |
| `m7.spatial.n_slides_loaded` | `4`<!-- @kv:m7.spatial.n_slides_loaded --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:n_slides_loaded` | `6c8f92aa0179` |
| `m7.spatial.proxy_mask_name` | `cell_occupancy_proxy_mask_15um`<!-- @kv:m7.spatial.proxy_mask_name --> | `M7_M8` | `artifacts/m7/m7_xenium_spatial_summary.json` | `json:proxy_mask_name` | `6c8f92aa0179` |
| `m7.stage` | `M7_M8`<!-- @kv:m7.stage --> | `M7_M8` | `artifacts/m7/m7_summary_report.json` | `json:stage` | `9779d0f5fc44` |
| `m7.wetlab.n_protocols_generated` | `0`<!-- @kv:m7.wetlab.n_protocols_generated --> | `M7_M8` | `artifacts/m7/wetlab_falsification_protocols.json` | `json:n_protocols_generated` | `d428011baba9` |
| `m7.wetlab.status` | `EMPTY_CANDIDATE_FAMILY_NO_PROTOCOLS`<!-- @kv:m7.wetlab.status --> | `M7_M8` | `artifacts/m7/wetlab_falsification_protocols.json` | `json:status` | `d428011baba9` |

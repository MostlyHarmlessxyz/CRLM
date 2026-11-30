**CRLM V2.7 completed M6 → M7 → M8.** Final verification passed with **zero integrity issues and zero orphans** across 1,724 provenance nodes. All 11 M8 files matched the Google Drive backup at `gdrive:CRLM_V2_staging/m8_out/`.

[Completion and scientific metrics summary](/home/mostly_harmless/Projects/CRLM/artifacts/audits/codex_g4_pipeline_chain_summary.md) · [Final report](/home/mostly_harmless/Projects/CRLM/artifacts/m8/CRLM_V2_FINAL_REPORT.md) · [Integrity closure receipt](/home/mostly_harmless/Projects/CRLM/artifacts/m8/m8_integrity_closure_report.json)

| Stage | Verified result |
| --- | --- |
| **M6** | Six external cohorts, 330 primary bags, and 5,280 prediction rows. The parallel `JointDev` and `Dev245` scGPT-512 shards each produced 1,320 rows with TF32 disabled. Both passed CPU–GPU parity with a maximum absolute difference of \(2.15\times10^{-6}\) and zero repeat-run drift. All 42 M6 acceptance tests passed. |
| **M7** | Four Xenium slides from three donors shared a 309-gene panel. The M5 freeze contained zero candidates and zero ligand–receptor axes, so M7 recorded zero spatial axis tests and zero wet-lab protocols. |
| **M8** | The packaged acceptance suite and the standalone `verify-stage` run each passed **47 of 47 test cases across all 16 canonical files**. The report includes five tables, two figures, and 141 verified Markdown bindings. |

On the pooled `EXT_E1` PairedBgMIL evaluation, JointDev weighted AUROC was **0.777 for PCA-32** and **0.628 for scGPT-512**, with end-to-end coverage of **56.6%** and **67.7%**, respectively. In the paired C3 comparison on shared lesions, JointDev scGPT-512 AUROC was lower by **0.296 for T/NK** and **0.200 for B/plasma**, each across nine common tumor donors. [Macro metrics](/home/mostly_harmless/Projects/CRLM/artifacts/m6/m6_macro_avg_3lineages.csv) · [Paired comparisons](/home/mostly_harmless/Projects/CRLM/artifacts/m6/m6_c1_c3_comparisons.json)

The run took about **85 minutes**. I scoped provenance read authorization reuse to repeated references to unchanged files within each operation. G4 used the repository’s permission-based sandbox because bubblewrap could not mount `/proc`. Local M8 ran in bubblewrap with the Intel Arc XPU disabled. [Provenance code](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/infra/provenance.py:125)
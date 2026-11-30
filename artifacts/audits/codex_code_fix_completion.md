CRLM V2.7 on branch `V2` passed the full CPU-only suite across all 16 canonical test files. **44 passed, 0 failed, 0 errors, and 0 skipped** in 277.76 seconds. `detect_placeholder_tests` returned **0 findings**.

| Audit | Findings closed | Previously surviving mutations caught |
|---|---:|---:|
| M5/M6 Round 2 | 10 P0 and 15 P1 | 11 of 11 |
| M7/M8 Round 3 | 1 P0, 9 P1, and 4 P2 | 8 of 8 |

- **Exact statistics.** M6 F1 and M7 frozen L–R now share exact rational sign-flip arithmetic with a `1e-15` mean tolerance. The three-donor and five-donor regressions return exactly `(0.125, 0.25)` and `(0.03125, 0.0625)` for the one- and two-sided tails. [Exact sign-flip implementation](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/evaluation/stats_f1_f2.py:104)
- **Stage handoffs and reporting.** M5 commits provenance before publishing the freeze lock. M6 records `artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet` and its SHA-256, and strict M7 verifies the pin. M8 checks report wording and source bindings, requires complete three-lineage figures, and can retry after a failed gate. [M6 handoff](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:3429)
- **Isolation and provenance.** Dev stages block and mask all four post-freeze artifact directories. The DAG verifier detects compressed tabular orphans and rejects nested inputs that resolve outside the repository. Temporary verification workspaces were removed, and no `artifacts/m5*`, `artifacts/m6*`, `artifacts/m7*`, or `artifacts/m8*` directories remain.

The live `artifacts/provenance_dag.json` had the same SHA-256 before and after the final run: `8162380c9eb58a5edb0904de08c26eb071f9f34ef4e53a2cef4907e285837a01`.

External stage handoffs were verified with synthetic fixtures on CPU. Production external-cohort execution and physical CUDA parity remain unverified.
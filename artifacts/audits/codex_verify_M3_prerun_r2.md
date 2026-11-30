**Verdict — FAIL.** Two P0 findings remain open, and one additional P1 affects candidate ranking. The production M3 run did not start. `artifacts/m3/` remained absent, and the real M4 Tier‑2 summary was still missing at the end of the audit.

### P0 findings

1. **R1 P0 #4 — The M4 lock accepts incomplete outer predictions.** `_validate_m4_prerequisites` accepted one `outer_0` prediction in each tier. It also accepted a summary claiming **777 combined predictions** for those two rows. The validator checks each parquet against its own declared count, but checks only that the combined count is positive and never verifies outer-fold coverage. The project’s integration fixture also passes the lock with one row per tier. [m3_discover_programs_and_rehearse.py:194](/home/mostly_harmless/Projects/CRLM/scripts/m3_discover_programs_and_rehearse.py:194), [test_12_nmf_unscale_and_subpop.py:1738](/home/mostly_harmless/Projects/CRLM/tests/test_12_nmf_unscale_and_subpop.py:1738)
2. **R1 P0 #5 — Strict NES accepts a sixth fold and counts an entirely unscored fold.** With `strict_missing_raise=True`, appending `outer_5` changed NES from **+2.062574 to −2.110145** and returned `OK`. Making every `outer_4` score `NaN` also returned `OK` with five folds reported. Coverage is checked on labels before finite scores are established, and unexpected folds enter the gene means. Wrong-model/protocol rows and a genuinely absent `outer_4` were correctly rejected. [dev_attrition_rehearsal.py:390](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/dev_attrition_rehearsal.py:390), [dev_attrition_rehearsal.py:423](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/dev_attrition_rehearsal.py:423)

### P1 findings

- **The ranking API accepts another candidate’s NES.** Test 12 supplies the NES for `Myeloid_P01` to `T_NK_P01`. The ranker recommended `T_NK_P01` and reported the Myeloid score, **3.293363**. It rejects missing and nonfinite NES, but never checks the result’s program ID or lineage. The production loop pairs these records correctly. [dev_attrition_rehearsal.py:1196](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/dev_attrition_rehearsal.py:1196), [test_12_nmf_unscale_and_subpop.py:1330](/home/mostly_harmless/Projects/CRLM/tests/test_12_nmf_unscale_and_subpop.py:1330)

### Verification

Both requested pytest files ran together on CPU: **5 passed, 0 skipped**, with four NMF convergence warnings. The synthetic integration fixture used RAM-backed storage because the filesystem was read-only. The audit used no external vault, CRLM cache, or GPU.

| Round‑1 checks | CPU probe results |
|---|---|
| P0 #1–#3 | One zero denominator among 21 confirmatory cells or 11 senders produced the required `CONFIRMATORY_SCORE_NE_ZERO_DENOM` or `LR_SCORE_NE_ZERO_DENOM` and `NaN`. F2 `None` gave Level‑2a, NumPy false gave Level‑4d, and NumPy true gave Level‑1. Of 200 rejected NMF factors, zero survived and zero clusters were retained. |
| P0 #4–#6 | Canonical output refused the Tier‑2 bypass, hyperparameter overrides, and `register_provenance=False`. False parity, empty macro tables, and individual parquet-count mismatches blocked. Missing ribosomal or stress measurements yielded `NaN` rho and invalidated a scope with five Dev164 quartets and one Dev245 pair. Zero variance also yielded `NaN`. |
| P1 #1–#3 | Discovery included a 25-cell bag. A 49-cell bag stayed outside Levels 3–5. With frozen settings, four folds raised `ValueError`, and five folds with only 29 positive genes yielded no program. All shared \(Z_Q=-\infty\) selected `All_T_NK`. |
| P1 #4–#5 | HK retained `FOS`, excluded `HSPA1A` and `DNAJB1`, and enforced all 39 + 42 Dev libraries. The manifest contained **75 donor–tissue units and 81 libraries**. All five F2 conditions held at their boundaries, ties stayed in F2, and a single zero baseline cell removed the lesion. |
| P1 #6–#8 | All **9 synthetic outputs** were DAG-registered with **0 orphans**. Exported 30-gene weights passed the scorer, with maximum sum error \(2.22\times10^{-16}\). All 15 fold diagnostics contained ordered HVGs and matching `sigma_f` vectors. The decomposition exported proportions and within-subpopulation means. Poisoning either manifest stopped execution before either bundle loader ran. Test 10 contained zero external cohort ID literals. Removing production unscaling in memory failed Test 12 at its program-recovery assertion. [test_12_nmf_unscale_and_subpop.py:298](/home/mostly_harmless/Projects/CRLM/tests/test_12_nmf_unscale_and_subpop.py:298) |

### Non-blocking observations

- The F2 API declares `bool | None`. An out-of-contract `np.nan` is truthy and produced Level‑1. The M3 rehearsal emits booleans. [reference_panel_hk.py:1065](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/reference_panel_hk.py:1065)
- The L–R zero-denominator result reported **10 senders** for 11 gated senders. Its rejection status and score were correct. [reference_panel_hk.py:1262](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/reference_panel_hk.py:1262)
- The standalone synthesis helper produced a 30-gene program when explicitly configured with `expected_n_folds=4`. Canonical M3 uses five. [program_discovery_nmf.py:702](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/program_discovery_nmf.py:702)
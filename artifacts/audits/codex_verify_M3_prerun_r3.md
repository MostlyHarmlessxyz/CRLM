**Verdict — FAIL. One P0 remains open.** The M4 prerequisite lock accepts a Tier‑1 attribution file containing an unexpected `outer_5`. The canonical NES check, candidate/NES identity check, and all three cleanups passed.

### P0 findings

**R2 P0 #1(c–d) — The lock checks attribution folds only for `JointDev_5Fold / PairedBgMIL / PCA-32`.** In an in-memory copy of the current Tier‑1 file, I changed one `T_NK / MeanPool-Linear` row from `outer_0` to `outer_5`. The validator accepted it with both summary counts intact: 3,288 predictions and 61,110 attributions. It also accepted a missing or entirely `NaN` `outer_4` for that model and for `Dev245_5Fold / PairedBgMIL`. The fold check needs to validate each represented attribution group against its protocol before selecting the rows used for NES. [m3_discover_programs_and_rehearse.py:229](/home/mostly_harmless/Projects/CRLM/scripts/m3_discover_programs_and_rehearse.py:229)

### P1 findings

None.

### CPU verification

| Check | Observed result |
|---|---|
| M4 predictions and provenance | One `outer_0` row in either tier or both tiers raised `ValueError`. An extra `outer_5` in either tier raised `ValueError`. The complete four-protocol, three-lineage fixture passed with 36 + 36 rows. A declared total of 777 failed. All nine synthetic M3 DAG nodes recorded all five M4 artifacts as direct inputs. |
| Canonical attributions and NES | The lock rejected missing, all-`NaN`, and extra folds in the canonical attribution group. For an extra `outer_5` or all-`NaN` `outer_4`, NES returned `NaN` with `MISSING_OR_INCOMPLETE_ATTRIBUTIONS` by default and raised `ValueError` in strict mode. Clean five-fold NES was **3.29336327139572**, bit-identical after shuffling the input rows. |
| Candidate identity | Passing either `Myeloid_P01` or `T_NK_P99` NES to candidate `T_NK_P01` raised `ValueError`. The matching NES ranked successfully. |
| Three cleanups | `f2_passed=float("nan")` raised `TypeError`. `LR_SCORE_NE_ZERO_DENOM` preserved exactly **11 senders and 13 receivers** with a zero on either side. `expected_n_folds=4` raised `ValueError`. |

**Non-blocking P2.** Explicitly passing `expected_outer_folds=()` allowed the standalone NES helper to return `OK` with one finite fold in strict mode. The production M3 caller explicitly supplies all five canonical folds. [NES helper:400](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/biology/dev_attrition_rehearsal.py:400) · [M3 caller:669](/home/mostly_harmless/Projects/CRLM/scripts/m3_discover_programs_and_rehearse.py:669)

The two requested pytest files finished with **5 passed, 0 skipped**, and four NMF convergence warnings. The live prerequisite check stopped at the missing `tier2_summary_report.json`. `artifacts/m3/` was absent before and after the audit.
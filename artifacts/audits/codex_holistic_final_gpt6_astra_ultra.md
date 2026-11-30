**Verdict: not ready for final sign-off.** The current `V2` working tree has **4 P1 findings and 2 P2 findings; no P0 finding was confirmed**.

1. **P1 — A source containing only ties can promote a candidate to Level-1.**

   The evidence tree classifies `abs(delta) < 1e-12` as a tie, but computes source means from the unadjusted values and then tests those means against zero. A positive rounding residue can therefore count as cross-source directional support despite `m_nontie_src1 == 0`. See [tie classification and source means](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/evaluation/evidence_tree.py:227) and the [Level-1 branch](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/evaluation/evidence_tree.py:322).

   **Verified reachability:** the actual confirmatory scorer produced a difference of `1.7763568394002505e-15` from two eligible, 60-cell integer-count lesions containing identical cell profiles in different orders. With five positive pairs and three passing quartets in the other source, adjudication returned Holm `p = 0.03125` and **Level-1**. Setting that tie-sized difference to zero returned **Level-4f**, as required by the [all-tied-source rule](/home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md:24).

   **Fix:** treat tolerance-classified ties as zero when computing source means for evidence adjudication and its diagnostic columns. Preserve the independent F2 quartet calculations.

2. **P1 — The supported CPU parity-reference handoff leaves an orphan that blocks M8 closure.**

   `run_m6_parity_ref_cpu()` writes its reference NPZ without registering provenance. Preparation adds that file to the archive’s payload, but registers only `exported_files`; the reference is not in that list. See the [reference producer](/home/mostly_harmless/Projects/CRLM/scripts/m6_external_colab_worker.py:498), [archive inclusion](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:1107), and [registration loop](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:1158).

   This is reachable through the existing handoff’s placement at `artifacts/m6_unsealed_staging/cpu_parity_ref.npz`, used by [Test 14](/home/mostly_harmless/Projects/CRLM/tests/test_14_boot_c1_meta_c2_route.py:2320). M8 scans that directory, and the [orphan check](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/infra/provenance.py:682) requires a registered node. An isolated in-memory DAG fixture reproduced `ORPHAN_ARTIFACT` for the reference. The current M6 code registers the imported `JointDev` and `Dev245` shard triples; the remaining defect concerns the CPU reference.

   **Fix:** register the generated reference with its actual frozen-model and encoder dependencies, and bind it into the package’s provenance.

3. **P1 — Independent normal-organ proportions receive zero-width bootstrap intervals.**

   The eight-dimension metrics always use percentile donor bootstrap for the donor×organ endpoint, including populations where each donor contributes exactly one organ. The [caller](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/evaluation/metrics_eight_dims.py:864) does not select the exact binomial interval required for independent integer donor proportions by the [specification](/home/mostly_harmless/Projects/CRLM/docs/v2_plan/00_master_specification.md:128).

   **Verified reachability:** a three-donor NC fixture with zero positives returned a 95% interval of **`[0, 0]`**. Exact Clopper–Pearson gives **`[0, 0.707598]`**, with a one-sided upper bound of **`0.631597`**. For one donor, the reported interval was missing. Separate “any sampled organ positive” fields contain exact intervals, but do not repair the donor×organ fields and represent a different endpoint in mixed-organ populations.

   **Fix:** use exact binomial intervals for independent single-organ strata. Retain donor clustering for estimates involving correlated organs and for paired method differences.

4. **P1 — Canonical GSE203608 ingestion can assign the locked v1 label without establishing the input version.**

   Both preparation routes filter `annotation_version` only when the column exists. They subsequently fill a missing version with `v1_126014_rows`. See the [merged-MTX route](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:1544), [delimited route](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:1588), and [automatic version assignment](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:1616).

   A metadata export lacking that column can therefore contain the wrong annotation or an incomplete in-vivo population and still acquire the required label. Retaining four MSS pairs satisfies the downstream MSS check without establishing the [locked annotation population](/home/mostly_harmless/Projects/CRLM/configs/datasets_v2.yaml:187). This is a producer-side gap; downstream checks of the generated label cannot detect it.

   **Fix:** establish the canonical annotation version and reconcile its declared in-vivo population before export. Missing version evidence must not become a verified version label.

5. **P2 — Valid M5 model abstentions disappear from M6 coverage denominators.**

   M5 explicitly permits [statistical abstention statuses](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/freeze/freeze_lock_builder.py:61). M6 then [skips every non-OK deployment slot](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:2792) and constructs metric jobs only from [existing prediction groups](/home/mostly_harmless/Projects/CRLM/scripts/m6_unseal_and_evaluate_external.py:3033).

   Consequently, a legitimately degenerate lineage has no explicit model-abstention row, no zero-coverage result, and no contribution to the [pooled bag denominators](/home/mostly_harmless/Projects/CRLM/src/crlm_v2/evaluation/metrics_eight_dims.py:1264). The three-lineage macro becomes non-estimable, but the underlying population accounting is still incomplete.

   **Fix:** construct coverage rows from the frozen deployment roster and external bag population, including non-evaluable slots with their status and denominator.

6. **P2 — M8 cannot regenerate a successful package after a legitimate M7 rerun.**

   M7 rewrites timestamped outputs and registers their new digests. Before rebuilding, M8 [verifies the entire previous DAG](/home/mostly_harmless/Projects/CRLM/scripts/m8_verify_and_package_report.py:62), including the old M8 nodes’ references to previous M7 bytes. That check runs [before report regeneration](/home/mostly_harmless/Projects/CRLM/scripts/m8_verify_and_package_report.py:161).

   Thus, even a clean M7 rerun with correctly registered outputs causes stale M8 input edges to fail. An isolated DAG fixture reproduced `INPUT_SHA256_MISMATCH` while all current artifact-node hashes remained valid.

   **Fix:** validate upstream artifacts and the existing package’s own bytes while allowing superseded M8 dependency edges to be replaced during regeneration.

Verification used the local `.venv-v2` on CPU with in-memory fixtures. The scorer-to-adjudication, normal-interval, and provenance probes reproduced the failures above. Exact three- and five-donor sign-flip tails and full-family Holm placeholders passed their controls. Xenium tile-exchange sums matched independent geometric calculations for both optimized branches under serial and two-thread ordered execution.

**Limitations:** this was a read-only implementation and handoff audit, not a production stage acceptance run. Full spawned-process execution, physical CUDA parity, and live-cohort results remain unverified. No repository files were modified, no stage jobs were started, `data/raw/vault_external` and live provenance were not accessed, and G4 sessions were left undisturbed.
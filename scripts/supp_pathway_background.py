"""Repeat M7 ORA and ranked GSEA on each lineage's model-selectable gene universe."""

from pathlib import Path

import pandas as pd

from crlm_v2.mechanism.pathway_enrichment import run_m7_pathway_enrichment_suite


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "artifacts/supplement_20261204/pathways"
    out.mkdir(parents=True, exist_ok=True)
    attr = pd.read_parquet(root / "artifacts/m4/tier1/tier1_gene_attributions.parquet")
    attr = attr.query("protocol=='JointDev_5Fold' and model_name=='PairedBgMIL' and representation=='PCA-32'")
    results = []
    for lineage in ("T_NK", "Myeloid", "B_Plasma"):
        subset = attr[attr.lineage == lineage]
        if set(subset.outer_fold) != {f"outer_{k}" for k in range(5)} or subset.diff_attr_LM_minus_PT.isna().any():
            raise ValueError(f"{lineage}: incomplete attribution")
        ora, gsea, summary, _ = run_m7_pathway_enrichment_suite(
            repo_root=root, nominated_candidates=[], program_full_loadings_df=None,
            paired_bg_mil_attributions_df=subset, measured_nuclear_genes=subset.gene.unique(),
            strict_canonical_inputs=False, n_perm=10_000,
        )
        for method, detail in (("ORA", ora), ("GSEA", gsea)):
            detail.to_parquet(out / f"{lineage}_{method}.parquet", index=False)
            results.append(dict(lineage=lineage, method=method, eligible_genes=summary["explicit_background_size"],
                                n_tests=len(detail), n_fdr05=int(detail.significant_fdr05.sum())))
    pd.DataFrame(results).to_csv(out / "selectable_background_summary.csv", index=False)


if __name__ == "__main__":
    main()

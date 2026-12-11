"""Export frozen external and held-out development patient contrasts and reconcile M4."""
from pathlib import Path

import numpy as np
import pandas as pd

from crlm_v2.cli.predict_cli import paired_tissue_readouts


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/extension_20261204/readouts"
KEY = ["protocol", "model_name", "representation", "lineage"]


def main():
    dev = pd.read_parquet(ROOT / "artifacts/m4/tier1/tier1_outer_predictions.parquet")
    ext = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet")
    ext = ext.loc[ext.is_traceable_unique & ~ext.is_nonmet_315534_pt].copy()
    ext["outer_fold"] = "frozen"
    records = []
    for label, scores in [("development_oof", dev), ("external_frozen", ext)]:
        for key, group in scores.groupby(KEY + ["cohort_id", "outer_fold"]):
            context = dict(zip(KEY + ["cohort_id", "outer_fold"], key, strict=True))
            for row in paired_tissue_readouts(group):
                records.append(dict(evaluation=label, **(context | row)))
    readouts = pd.DataFrame(records).sort_values(["cohort_id", "donor_uid", "lineage"] + KEY[:3])
    summary = (readouts.query("evaluation=='development_oof'").groupby(KEY)
               .agg(new_pairs=("D_T", "count"), new_quartets=("D_N", "count"),
                    new_signed_mean=("D_T_minus_D_N", "mean")).reset_index())
    archive = pd.read_csv(ROOT / "artifacts/m4/tier1/tier1_metrics_summary.csv")
    archive = archive.loc[archive.lineage != "MACRO_AVG_3LINEAGES", KEY + ["n_pair", "n_quartet", "quartet_mean_D_T_minus_D_N"]]
    check = archive.merge(summary, on=KEY, how="left", validate="one_to_one")
    np.testing.assert_array_equal(check.n_pair, check.new_pairs.fillna(0))
    np.testing.assert_array_equal(check.n_quartet, check.new_quartets.fillna(0))
    np.testing.assert_allclose(check.new_signed_mean, check.quartet_mean_D_T_minus_D_N,
                               rtol=0, atol=1e-9, equal_nan=True)
    OUT.mkdir(parents=True, exist_ok=True)
    readouts.to_csv(OUT / "patient_paired_readouts.csv", index=False)
    check.to_csv(OUT / "development_reconciliation.csv", index=False)
    print(readouts.groupby("evaluation").agg(pairs=("D_T", "count"), quartets=("D_N", "count")))
    print(f"Reconciled {len(check)} model/protocol/lineage settings.")


if __name__ == "__main__":
    main()

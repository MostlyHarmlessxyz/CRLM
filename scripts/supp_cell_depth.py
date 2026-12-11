"""Sensitivity of archived external PairedBgMIL decisions to the number of scored cells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crlm_v2.biology.subpop_spec import load_frozen_subpop_gates_config
from crlm_v2.cli.predict_cli import load_predictor_bundle
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.qc.lineage_gate_m2 import load_gate_axis_genes
from m6_unseal_and_evaluate_external import load_exported_m6_external_bags


def run(device):
    root = Path(__file__).resolve().parents[1]
    out = root / "artifacts/supplement_20261204/cell_depth"
    out.mkdir(parents=True, exist_ok=True)
    bags, _, _, _ = load_exported_m6_external_bags(
        root, root / "artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet",
        gate_axis_genes=load_gate_axis_genes(root / "configs/gate_axis_g_gate.txt", stage="M6"),
        subpop_cfg=load_frozen_subpop_gates_config(repo_root=root, stage="M6"),
    )
    archive = pd.read_parquet(root / "artifacts/m6/m6_external_predictions.parquet")
    ref = archive.query("protocol=='JointDev' and representation=='PCA-32' and model_name=='PairedBgMIL'")
    ref = ref[ref.is_traceable_unique & ~ref.is_nonmet_315534_pt & ~ref.is_abstained &
              ref.cohort_id.isin(["GSE225857", "GSE315534", "E-MTAB-11536"]) &
              ((ref.cohort_id != "E-MTAB-11536") | (ref.stimulation_condition == "unstimulated"))].set_index("bag_key")
    rows = []
    with torch.inference_mode():
        for lineage, group in bags.items():
            predictor, _ = load_predictor_bundle(root / f"artifacts/m5/deployed_models/JointDev/PCA-32/PairedBgMIL/{lineage}",
                                                 stage="M6", repo_root=root)
            for member in predictor.members:
                member.model.to(device).eval()
            for bag in group:
                if bag.bag_key not in ref.index:
                    continue
                embedded = []
                for member in predictor.members:
                    projected = member.pca_encoder.transform_bag(bag)
                    if not projected.gate_passed:
                        raise ValueError(f"Coverage changed for {bag.bag_key}")
                    embedded.append(torch.as_tensor(projected.embeddings, device=device))
                original = float(np.mean([member.model.forward_single_bag(x)[0].item()
                                          for member, x in zip(predictor.members, embedded)]))
                stored = ref.loc[bag.bag_key]
                np.testing.assert_allclose(original, stored.s_bar, atol=1e-4, rtol=1e-5)
                for n in (50, 200):
                    if bag.n_cells < n:
                        continue
                    draws = [np.sort(make_numpy_rng("supp_cell_depth", bag.bag_key, n, r).choice(bag.n_cells, n, replace=False))
                             for r in range(20)]
                    index = torch.as_tensor(np.concatenate(draws), device=device)
                    slices = [(r*n, (r+1)*n) for r in range(20)]
                    scores = np.mean([member.model.forward_packed(x[index], slices).logits.detach().cpu().numpy()
                                      for member, x in zip(predictor.members, embedded)], axis=0)
                    for r, v in enumerate(scores):
                        rows.append(dict(bag_key=bag.bag_key, lineage=lineage, cohort_id=bag.cohort_id,
                                         donor_uid=bag.donor_uid, tissue_type=bag.tissue_type, n_original=bag.n_cells,
                                         n_sample=n, replicate=r, score=v, full_score=original, archived_score=stored.s_bar,
                                         flip_zero=int((v >= 0) != bool(stored.y_hat_0)),
                                         flip_sens75=int((v >= predictor.tau_raw_sens75) != bool(stored.y_hat_sens75))))
    detail = pd.DataFrame(rows)
    if set(detail.bag_key) != set(ref.index) or not np.isfinite(detail.score).all():
        raise ValueError("Incomplete depth resampling for scorable primary bags")
    detail.to_parquet(out / "resampled_scores.parquet", index=False)
    bag_summary = detail.groupby(["n_sample", "lineage", "donor_uid", "bag_key"], as_index=False).agg(
        fraction_flip_zero=("flip_zero", "mean"), fraction_flip_sens75=("flip_sens75", "mean"),
        any_flip_zero=("flip_zero", "max"), any_flip_sens75=("flip_sens75", "max"))
    summary = bag_summary.groupby(["n_sample", "lineage"]).agg(
        n_bags=("bag_key", "size"), n_donors=("donor_uid", "nunique"), n_bags_any_flip_zero=("any_flip_zero", "sum"),
        n_bags_any_flip_sens75=("any_flip_sens75", "sum"))
    rates = bag_summary.groupby(["n_sample", "lineage", "donor_uid"])[["fraction_flip_zero", "fraction_flip_sens75"]].mean()
    summary.join(rates.groupby(["n_sample", "lineage"]).mean()).to_csv(out / "threshold_stability.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["xpu", "cuda", "cpu"], default="xpu")
    run(parser.parse_args().device)

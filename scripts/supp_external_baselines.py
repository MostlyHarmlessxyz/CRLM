"""Post-freeze JointDev transfer of the two strong M4 baselines."""

import argparse
import json
import pickle
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crlm_v2.biology.subpop_spec import load_frozen_subpop_gates_config
from crlm_v2.encoders.fold_pca import load_lineage_bags_from_m1_m2
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.models.classical_ml import fit_classical_predictor
from crlm_v2.models.scmild_wrapper import SCMILD_CONTINUOUS_MODEL, fit_scmild_predictor
from crlm_v2.qc.lineage_gate_m2 import load_gate_axis_genes


LINEAGES = ("T_NK", "Myeloid", "B_Plasma")
METHODS = ("ElasticNet", SCMILD_CONTINUOUS_MODEL)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/supplement_20261204/external_baselines"


def fit_models(lineage, device):
    stage = "M5_FREEZE"
    assert_stage_sandbox_active(stage, repo_root=ROOT)
    bags, _ = load_lineage_bags_from_m1_m2(ROOT, lineage=lineage, stage=stage)
    if {b.cohort_id for b in bags} != {"GSE164522", "GSE245552"}:
        raise ValueError("JointDev must contain the two development cohorts")
    config = load_frozen_subpop_gates_config(repo_root=ROOT, stage=stage)
    axis = load_gate_axis_genes(ROOT / "configs/gate_axis_g_gate.txt", stage=stage)
    records = []
    for name in METHODS:
        start = time.monotonic()
        if name == "ElasticNet":
            predictor = fit_classical_predictor(bags, model_name=name, representation="PCA-32")
        else:
            predictor = fit_scmild_predictor(
                bags, model_name=name, protocol="JointDev_5Fold", train_device=device,
                subpop_cfg=config, gate_axis_genes=axis,
            )
        if not predictor.is_evaluable or not np.isfinite(predictor.tau_raw_sens75):
            raise ValueError(f"{lineage}/{name}: unusable fit ({predictor.status})")
        with (OUT / f"{lineage}_{name}.pkl").open("wb") as f:
            pickle.dump(predictor, f, protocol=pickle.HIGHEST_PROTOCOL)
        records.append(dict(
            lineage=lineage, model=name, n_bags=len(bags), n_donors=len({b.donor_uid for b in bags}),
            n_members=len(predictor.members), fit_seconds=time.monotonic() - start,
            trainable_params_per_member=predictor.trainable_params_per_member,
            backend="cpu" if name == "ElasticNet" else device,
            gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") and name != "ElasticNet" else None,
            hostname=socket.gethostname(), torch_version=torch.__version__,
            tau_raw_sens75=predictor.tau_raw_sens75, achieved_oof_sens75=predictor.oof_achieved_sens75,
        ))
        print(lineage, name, records[-1]["fit_seconds"], flush=True)
    (OUT / f"fit_{lineage}.json").write_text(json.dumps(records, indent=2) + "\n")


def score_models():
    from m6_unseal_and_evaluate_external import load_exported_m6_external_bags

    assert_stage_sandbox_active("M6", repo_root=ROOT)
    axis = load_gate_axis_genes(ROOT / "configs/gate_axis_g_gate.txt", stage="M6")
    config = load_frozen_subpop_gates_config(repo_root=ROOT, stage="M6")
    bags, _, _, _ = load_exported_m6_external_bags(
        ROOT, ROOT / "artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet",
        gate_axis_genes=axis, subpop_cfg=config,
    )
    archive = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet")
    reference = archive.query("protocol=='JointDev' and representation=='PCA-32' and model_name=='PairedBgMIL'")
    metadata = reference.drop(columns=["model_name", "representation", "is_abstained", "abstain_reason",
        "s_bar", "p_T", "y_hat_0", "y_hat_sens75", "tau_raw_0", "tau_raw_sens75", "inference_ms"])
    output = []
    for lineage in LINEAGES:
        for name in METHODS:
            with (OUT / f"{lineage}_{name}.pkl").open("rb") as f:
                predictor = pickle.load(f)
            rows = []
            for bag in bags[lineage]:
                score = predictor.predict_bag(bag) if bag.is_eligible else None
                rows.append(dict(
                    bag_key=bag.bag_key, model_name=name, representation=predictor.representation,
                    is_abstained=score is None or score.is_abstained,
                    abstain_reason=score.abstain_reason if score else bag.bag_status,
                    s_bar=score.s_bar if score else np.nan, p_T=score.p_T if score else np.nan,
                    y_hat_0=score.y_hat_0 if score else None, y_hat_sens75=score.y_hat_sens75 if score else None,
                    tau_raw_0=predictor.tau_raw_0, tau_raw_sens75=predictor.tau_raw_sens75,
                    inference_ms=score.inference_ms if score else np.nan,
                ))
            base = metadata[metadata.lineage == lineage]
            scores = pd.DataFrame(rows)
            if set(scores.bag_key) != set(base.bag_key):
                raise ValueError(f"{lineage}: M6 reference and primary bag identities differ")
            output.append(base.merge(scores, on="bag_key", validate="one_to_one"))
            print(lineage, name, len(scores), flush=True)
    predictions = pd.concat(output, ignore_index=True)
    if not np.isfinite(predictions.loc[~predictions.is_abstained, ["s_bar", "p_T"]]).all().all():
        raise ValueError("Nonfinite scored bag")
    predictions.to_parquet(OUT / "predictions.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fitting = sub.add_parser("fit")
    fitting.add_argument("--lineage", required=True, choices=LINEAGES)
    fitting.add_argument("--device", default="cuda", choices=["cuda", "xpu", "cpu"])
    sub.add_parser("score")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        fit_models(args.lineage, args.device)
    else:
        score_models()

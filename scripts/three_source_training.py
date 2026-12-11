"""Patient-level three-source PairedBgMIL/PCA refits and held-out gene attribution."""

import argparse
import fcntl
import json
import os
import pickle
import socket
import time

import numpy as np
import pandas as pd
import torch

from crlm_v2.encoders.fold_pca import load_lineage_bags_from_m1_m2
from crlm_v2.qc.lineage_gate_m2 import CANONICAL_LINEAGES as LINEAGES
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.models.fit_operator import DEFAULT_TRAIN_STEPS, build_default_grid, fit_predictor
from crlm_v2.splits.donor_splitter import _build_inner_folds_payload, stratified_donor_kfold

from three_source_data import COHORT, ROOT, TRAINING, load_capture_bags

COHORTS = ("GSE164522", "GSE245552", COHORT)
JOINT = "JointDev_5Fold"
MODEL = "PairedBgMIL"
REP = "PCA-32"


def prepare():
    """Freeze donor folds using only identity and sampled tissue, prior to any refit."""
    TRAINING.mkdir(parents=True, exist_ok=True)
    prior = json.loads((ROOT / "artifacts/m1/donor_splits.json").read_text())
    patients = prior["donor_summary"].copy()
    old_idx = pd.read_parquet(ROOT / "artifacts/m2/lineage_bags_index.parquet")
    capture = pd.read_csv(ROOT / "artifacts/supplement_20261204/capture_qc/paired_predictions.csv")
    capture = capture[capture.model_name == MODEL].rename(columns={
        "is_m2_eligible_capture": "is_eligible", "n_pure_capture": "n_pure_cells"})
    capture["cohort_id"] = COHORT
    for uid, frame in capture.drop_duplicates("library_uid").groupby("donor_uid"):
        tissue_counts = frame.tissue_type.value_counts()
        tissues = set(tissue_counts.index)
        patients[uid] = dict(
            cohort_id=COHORT, library_uids=sorted(frame.library_uid), n_libraries=len(frame),
            **{f"has_{t}": t in tissues for t in ("PT", "LM", "NC", "NL")},
            **{f"n_{t}": int(tissue_counts.get(t, 0)) for t in ("PT", "LM", "NC", "NL")},
            is_tumor_pair={"PT", "LM"} <= tissues, is_normal_pair={"NC", "NL"} <= tissues,
            is_quartet={"PT", "LM", "NC", "NL"} <= tissues,
        )
    donors = sorted(patients)
    if len(donors) != 32 or len(capture) != 99:
        raise ValueError("Expected 26 existing and six traceable GSE225857 donors")
    folds = stratified_donor_kfold(donors, patients, n_splits=5,
                                   rng=make_numpy_rng("donor_splits", "three_source", "outer"))
    split = dict(cohorts=list(COHORTS), donor_summary=patients, protocols={})
    for protocol, heldouts in [(JOINT, folds)] + [
        (f"LOCO_{cohort}", [[d for d in donors if patients[d]["cohort_id"] == cohort]])
        for cohort in COHORTS]:
        tasks = []
        for i, held in enumerate(heldouts):
            tr = sorted(set(donors) - set(held))
            inner, _ = _build_inner_folds_payload(
                tr, patients, n_inner=5, rng=make_numpy_rng("donor_splits", "three_source", protocol, i))
            tasks.append(dict(outer_fold=i, train_donors=tr, test_donors=sorted(held), inner_folds=inner))
        split["protocols"][protocol] = dict(outer_folds=tasks)
    (TRAINING / "clinical_splits.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n")
    roster = pd.concat([old_idx, capture], ignore_index=True)
    patient_rows = []
    for (cohort, lineage, uid), frame in roster.groupby(["cohort_id", "lineage", "donor_uid"]):
        any_tissue = set(frame.tissue_type)
        eligible = set(frame.loc[frame.is_eligible, "tissue_type"])
        patient_rows.append(dict(
            cohort_id=cohort, lineage=lineage, donor_uid=uid,
            sampled_pair={"PT", "LM"} <= any_tissue, sampled_quartet={"PT", "LM", "NC", "NL"} <= any_tissue,
            m2_pair={"PT", "LM"} <= eligible, m2_quartet={"PT", "LM", "NC", "NL"} <= eligible))
    roster = pd.DataFrame(patient_rows)
    roster.to_csv(TRAINING / "patient_roster.csv", index=False)
    write_patient_counts(roster)


def write_patient_counts(roster):
    fields = [f for f in ("sampled_pair", "sampled_quartet", "m2_pair", "m2_quartet",
                          "scored_pair", "scored_quartet") if f in roster]
    roster.groupby(["cohort_id", "lineage"], as_index=False).agg(
        n_donors=("donor_uid", "size"), **{field: (field, "sum") for field in fields}
    ).to_csv(TRAINING / "patient_counts.csv", index=False)


def _bags(lineage, donors, eligible_only):
    old = [d for d in donors if not d.startswith(COHORT + "::")]
    bags = []
    if old:
        bags, _ = load_lineage_bags_from_m1_m2(ROOT, lineage=lineage, donor_uids=old,
                                               eligible_only=eligible_only, stage="M4_TIER0_TIER1")
    new = set(donors) - set(old)
    if new:
        capture = load_capture_bags(lineage, new)
        bags.extend(b for b in capture if not eligible_only or b.is_eligible)
    if set(b.donor_uid for b in bags) - set(donors):
        raise ValueError("Loaded a donor outside the assigned partition")
    return bags


def run(task_id, lineage, phase, device):
    plan = json.loads((TRAINING / "clinical_splits.json").read_text())["protocols"]
    tasks = [(p, f) for p, proto in plan.items() for f in proto["outer_folds"]]
    protocol, fold = tasks[task_id]
    label = f"outer_{fold['outer_fold']}" if protocol == JOINT else "loco"
    dest = TRAINING / "fits" / protocol / label / lineage
    dest.mkdir(parents=True, exist_ok=True)
    os.environ["CRLM_FIREWALL_LOG"] = str(dest / "input_access.jsonl")
    if set(fold["train_donors"]) & set(fold["test_donors"]):
        raise ValueError("Overlapping train and test patient identifiers")
    torch.set_num_threads(2)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    if phase == "train":
        with (dest / ".train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (dest / "fit.json").is_file():
                if not (dest / "predictor.pkl").is_file():
                    raise FileNotFoundError(dest / "predictor.pkl")
                print("completed fit", protocol, label, lineage, flush=True)
                return
            train_one(fold, protocol, label, lineage, device, dest)
        return
    with (dest / "predictor.pkl").open("rb") as f:
        predictor = pickle.load(f)
    for member in predictor.members:
        member.model.to(device)
    bags = _bags(lineage, fold["test_donors"], False)
    rows, attribution = [], []
    for bag in bags:
        pred = predictor.predict_bag(bag, compute_gene_attribution=protocol == JOINT)
        metadata = dict(protocol=protocol, outer_fold=label, representation=REP, model_name=MODEL,
                        lineage=lineage, cohort_id=bag.cohort_id, tissue_type=bag.tissue_type,
                        donor_uid=bag.donor_uid, lesion_uid=bag.lesion_uid, library_uid=bag.library_uid,
                        bag_key=bag.bag_key)
        rows.append(dict(**metadata, is_m2_eligible=bag.is_eligible, is_abstained=pred.is_abstained,
                         abstain_reason=pred.abstain_reason, s_bar=pred.s_bar, p_T=pred.p_T,
                         y_hat_0=pred.y_hat_0, y_hat_sens75=pred.y_hat_sens75,
                         tau_raw_sens75=predictor.tau_raw_sens75, inference_ms=pred.inference_ms))
        if protocol == JOINT and not pred.is_abstained:
            if not pred.gene_attributions or not pred.gene_weights:
                raise ValueError(f"Missing held-out gene attribution at {bag.bag_key}")
            if not np.isclose(sum(pred.gene_attributions.values()) + pred.mean_beta0, pred.s_bar, atol=1e-4):
                raise ValueError(f"Attribution conservation failed at {bag.bag_key}")
            attribution.extend(dict(**metadata, gene=g, gene_attribution=v, gene_weight=pred.gene_weights[g])
                               for g, v in pred.gene_attributions.items())
    if protocol == JOINT:
        pd.DataFrame(attribution).to_parquet(dest / "gene_attributions.parquet", index=False)
    pd.DataFrame(rows).to_parquet(dest / "predictions.parquet", index=False)
    print("scored", protocol, label, lineage, len(rows), flush=True)


def train_one(fold, protocol, label, lineage, device, dest):
    bags = _bags(lineage, fold["train_donors"], True)
    inner = [(s["train_donors"], s["val_donors"]) for s in fold["inner_folds"]]
    start = time.monotonic()
    predictor = fit_predictor(bags, model_name=MODEL, representation=REP, inner_splits=inner,
                              train_device=device)
    elapsed = time.monotonic() - start
    stats = dict(lineage=lineage, protocol=protocol, outer_fold=label, status=predictor.status,
                 fit_seconds=elapsed, host=socket.gethostname(), device=device,
                 gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                 train_steps=DEFAULT_TRAIN_STEPS, grid_size=len(build_default_grid(MODEL)),
                 n_members=len(predictor.members), inner_fold_donors=predictor.inner_fold_donors,
                 gamma_star=predictor.gamma_star.tag() if predictor.gamma_star else None,
                 dual_class_report=predictor.dual_class_report)
    for member in predictor.members:
        member.model.cpu()
    with (dest / "predictor.pkl.tmp").open("wb") as f:
        pickle.dump(predictor, f, protocol=pickle.HIGHEST_PROTOCOL)
    (dest / "predictor.pkl.tmp").replace(dest / "predictor.pkl")
    (dest / "fit.json.tmp").write_text(json.dumps(stats, indent=2) + "\n")
    (dest / "fit.json.tmp").replace(dest / "fit.json")
    print(protocol, label, lineage, predictor.status, f"{elapsed:.1f}s", flush=True)


def aggregate():
    from crlm_v2.evaluation.metrics_eight_dims import compute_eight_dim_metrics
    from supp_patient_benchmarks import summarize
    pred_files = sorted((TRAINING / "fits").glob("*/*/*/predictions.parquet"))
    if len(pred_files) != 24:
        raise RuntimeError(f"Expected 24 completed lineage fits, found {len(pred_files)}")
    data = pd.concat([pd.read_parquet(p) for p in pred_files], ignore_index=True)
    if len(data) != 684 or data.duplicated(["protocol","bag_key"]).any():
        raise ValueError("Three-source held-out predictions have incomplete or overlapping coverage")
    splits = json.loads((TRAINING / "clinical_splits.json").read_text())["protocols"]
    for path in pred_files:
        protocol, outer, lineage = path.parts[-4:-1]
        fold_idx = int(outer.removeprefix("outer_")) if outer != "loco" else 0
        expected = splits[protocol]["outer_folds"][fold_idx]
        held = set(expected["test_donors"])
        predictions = data[(data.protocol == protocol) & (data.outer_fold == outer) & (data.lineage == lineage)]
        if set(predictions.donor_uid) != held:
            raise ValueError(f"Predicted patients differ from planned held-out patients in {path.parent}")
        fit = json.loads((path.parent / "fit.json").read_text())
        if fit["train_steps"] != DEFAULT_TRAIN_STEPS or fit["grid_size"] != len(build_default_grid(MODEL)):
            raise ValueError(f"Unexpected training budget in {path.parent}")
        for actual, planned in zip(fit["inner_fold_donors"], expected["inner_folds"], strict=True):
            for role in ("train_donors", "val_donors"):
                used = set(actual[role])
                if used & held or not used.issubset(planned[role]):
                    raise ValueError(f"Unexpected {role} in {path.parent}")
    data.to_parquet(TRAINING / "outer_predictions.parquet", index=False)
    attr = [pd.read_parquet(p) for p in sorted((TRAINING / "fits").glob("*/*/*/gene_attributions.parquet"))]
    attrs = pd.concat(attr, ignore_index=True)
    if set(attrs.bag_key) != set(data.loc[data.protocol.eq(JOINT) & ~data.is_abstained, "bag_key"]):
        raise ValueError("Attributions do not cover all scored joint-development bags")
    attrs.to_parquet(TRAINING / "jointdev_bag_gene_attributions.parquet", index=False)
    keys = ["protocol", "outer_fold", "lineage", "representation", "model_name", "gene"]
    fold_weights = attrs.groupby(keys).gene_weight.mean().rename("mean_gene_weight")
    tissues = attrs[attrs.tissue_type.isin(["LM", "PT"])].groupby(
        keys + ["tissue_type"]).gene_attribution.mean().unstack("tissue_type")
    fold_attr = fold_weights.to_frame().join(tissues.reindex(columns=["LM", "PT"]).fillna(0)).fillna(0)
    fold_attr = fold_attr.rename(columns={"LM": "mean_attr_LM", "PT": "mean_attr_PT"})
    fold_attr["diff_attr_LM_minus_PT"] = fold_attr.mean_attr_LM - fold_attr.mean_attr_PT
    fold_attr.reset_index().to_parquet(TRAINING / "jointdev_fold_gene_attributions.parquet", index=False)
    summarize(data).to_csv(TRAINING / "protocol_metrics.csv", index=False)
    stats = []
    for (protocol, lin), frame in data.groupby(["protocol","lineage"]):
        stats.append(dict(protocol=protocol, **compute_eight_dim_metrics(
            frame, cohort_id=protocol, lineage=lin, model_name=MODEL, representation=REP,
            stratify_by_source=True, boot_seed_tokens=("three_source", protocol, lin))))
    pd.DataFrame(stats).to_csv(TRAINING / "lineage_metrics.csv",index=False)
    roster = pd.read_csv(TRAINING / "patient_roster.csv")
    scored = data[(data.protocol == JOINT) & ~data.is_abstained]
    tissues = scored.groupby(["lineage","donor_uid"]).tissue_type.agg(set)
    for name, required in [("scored_pair", {"PT","LM"}), ("scored_quartet", {"PT","LM","NC","NL"})]:
        roster[name] = [required <= tissues.get((r.lineage,r.donor_uid),set()) for r in roster.itertuples()]
    roster.to_csv(TRAINING / "patient_roster.csv", index=False)
    write_patient_counts(roster)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["prepare", "train", "predict", "aggregate"])
    parser.add_argument("--task", type=int, choices=range(8))
    parser.add_argument("--lineage", choices=LINEAGES)
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu", "xpu"])
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare()
    elif args.operation == "aggregate":
        aggregate()
    else:
        if args.task is None or args.lineage is None:
            parser.error("--task and --lineage are required")
        run(args.task, args.lineage, args.operation, args.device)

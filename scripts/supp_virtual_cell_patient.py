"""Frozen ConvergeBio specimen embeddings and a patient-held-out PT/LM linear probe."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel

from crlm_v2.biology.subpop_spec import load_frozen_subpop_gates_config
from crlm_v2.encoders.fold_pca import load_lineage_bags_from_m1_m2, normalize_bag_on_gene_axis
from crlm_v2.evaluation.method_comparisons import compare_c1_c3_delta_auroc
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.models.fit_operator import compute_lesion_weights
from crlm_v2.qc.lineage_gate_m2 import load_gate_axis_genes
from supp_patient_benchmarks import LINEAGES, summarize


ROOT = Path(__file__).resolve().parents[1]
REVISION = "cf1657235cb43a362522026e3b3cfad79691c973"
CHECKPOINT = ROOT / "artifacts/v2_cache/convergebio" / REVISION
OUT = ROOT / "artifacts/convergebio_20261211"
METHOD = "ConvergeBio-VirtualCell-Linear"
REP = "VirtualCellPatient-512"
PRIMARY = ("GSE225857", "GSE315534", "E-MTAB-11536")
IDS = ["cohort_id", "donor_uid", "tissue_type", "lesion_uid", "library_uid", "lineage"]


def load_encoder(device):
    model, info = AutoModel.from_pretrained(
        CHECKPOINT, local_files_only=True, trust_remote_code=True, output_loading_info=True
    )
    if any(info.values()):
        raise ValueError(f"Incomplete checkpoint load: {info}")
    genes = pd.Index((CHECKPOINT / "gene_names.txt").read_text().splitlines())
    if not genes.is_unique or len(genes) != model.config.n_genes:
        raise ValueError("Vocabulary does not match the checkpoint input")
    return model.patient_embedder.eval().to(device), genes


@torch.inference_mode()
def encode(bag, encoder, vocabulary, device):
    # Normalize over the library's measured genes before projecting onto the fixed model axis.
    expression, measured, _ = normalize_bag_on_gene_axis(bag, bag.genes)
    positions = vocabulary.get_indexer(measured)
    keep = positions >= 0
    if not keep.any():
        raise ValueError(f"No measured model genes for {bag.bag_key}")
    observed = expression[:, keep].astype(np.float32)
    target = positions[keep]
    embeddings = []
    # Only the cell MLP is chunked. Attention normalizes over all cells of the specimen.
    # Split evenly so the upstream encoder's minimum batch of two also holds for the last chunk.
    for indices in np.array_split(np.arange(bag.n_cells), (bag.n_cells + 255) // 256):
        cells = np.zeros((len(indices), len(vocabulary)), dtype=np.float32)
        cells[:, target] = observed[indices].toarray()
        embeddings.append(encoder.cell_embedder(torch.from_numpy(cells).to(device)))
    vector = encoder.aggregator.aggregate(torch.cat(embeddings)[None, :, :])[0].cpu().numpy()
    if vector.shape != (encoder.get_embedding_dim(),) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid specimen embedding for {bag.bag_key}")
    return vector, len(target)


def fit_head(rows, vectors):
    tumors = rows.loc[rows.tissue_type.isin(["PT", "LM"])]
    # Average technical replicates before assigning equal weight to each patient's lesions.
    groups = tumors.groupby(["donor_uid", "tissue_type", "lesion_uid"], sort=True)
    features = np.stack([vectors[group.index].mean(axis=0) for _, group in groups])
    lesions = groups.size().reset_index(name="n_libraries")
    weights = compute_lesion_weights(list(lesions.itertuples())) * len(lesions)
    scaler = StandardScaler().fit(features, sample_weight=weights)
    model = LogisticRegression(C=1.0, max_iter=1000).fit(
        scaler.transform(features), lesions.tissue_type.eq("LM"), sample_weight=weights
    )
    # Store the equivalent hyperplane on the original frozen embedding coordinates.
    coef = model.coef_[0] / scaler.scale_
    return coef, model.intercept_[0] - scaler.mean_ @ coef


def development(encoder, vocabulary, device):
    split = json.loads((ROOT / "artifacts/m1/donor_splits.json").read_text())
    folds = split["protocols"]["JointDev_5Fold"]["outer_folds"]
    index = pd.read_parquet(ROOT / "artifacts/m2/lineage_bags_index.parquet")
    rows, vectors = [], []
    for donor in sorted(index.donor_uid.unique()):
        bags, _ = load_lineage_bags_from_m1_m2(ROOT, donor_uids=[donor], stage="M4_TIER0_TIER1")
        for bag in bags:
            vec, matched = encode(bag, encoder, vocabulary, device)
            vectors.append(vec)
            rows.append(dict(**{k: getattr(bag, k) for k in IDS}, bag_key=bag.bag_key,
                             n_cells=bag.n_cells, n_model_genes_measured=matched))
        print(donor, len(rows), flush=True)
    data = pd.DataFrame(rows)
    if set(zip(data.library_uid, data.lineage)) != set(
        index.loc[index.is_eligible, ["library_uid", "lineage"]].itertuples(index=False, name=None)
    ) or data.bag_key.duplicated().any():
        raise ValueError("Development embedding coverage differs from the eligible M2 roster")
    features = np.stack(vectors)
    data["s_bar"] = np.nan
    heads = {}
    for lineage, group in data.groupby("lineage"):
        for fold in folds:
            train, test = set(fold["train_donors"]), set(fold["test_donors"])
            held = group.index[group.donor_uid.isin(test)]
            if train & test or data.loc[held, "s_bar"].notna().any():
                raise ValueError("Overlapping development patients or duplicate held-out predictions")
            coef, intercept = fit_head(group[group.donor_uid.isin(train)], features)
            data.loc[held, "s_bar"] = features[held] @ coef + intercept
            data.loc[held, "outer_fold"] = int(fold["outer_fold"])
        heads[lineage + "_coef"], heads[lineage + "_intercept"] = fit_head(group, features)
    if not np.isfinite(data.s_bar).all():
        raise ValueError("Missing or nonfinite held-out score")
    data = data.assign(protocol="JointDev_5Fold", model_name=METHOD, representation=REP,
                       is_abstained=False, p_T=expit(data.s_bar))
    data.to_parquet(OUT / "development_predictions.parquet", index=False)
    summarize(data, dev_index=index).to_csv(OUT / "development_metrics.csv", index=False)
    np.savez(OUT / "development_heads.npz", revision=REVISION, **heads)


def external(encoder, vocabulary, device):
    from m6_unseal_and_evaluate_external import load_exported_m6_external_bags

    with np.load(OUT / "development_heads.npz") as bundle:
        if bundle["revision"].item() != REVISION:
            raise ValueError("Linear probe and encoder revisions differ")
        heads = {lin: (bundle[lin + "_coef"], bundle[lin + "_intercept"]) for lin in LINEAGES}
    archive = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet")
    main = archive[(archive.protocol == "JointDev") & (archive.model_name == "PairedBgMIL")
                   & archive.cohort_id.isin(PRIMARY) & archive.is_traceable_unique & ~archive.is_nonmet_315534_pt
                   & (archive.cohort_id.ne("E-MTAB-11536") | archive.stimulation_condition.eq("unstimulated"))]
    roster = main[main.representation == "PCA-32"][IDS + ["bag_key", "organ_code", "is_m2_eligible"]]
    selected = set(roster.bag_key)
    bags, _, _, _ = load_exported_m6_external_bags(
        ROOT, ROOT / "artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet",
        gate_axis_genes=load_gate_axis_genes(ROOT / "configs/gate_axis_g_gate.txt", stage="M6"),
        subpop_cfg=load_frozen_subpop_gates_config(repo_root=ROOT, stage="M6"),
    )
    rows = []
    for lineage in LINEAGES:
        coef, intercept = heads[lineage]
        for bag in bags[lineage]:
            if bag.bag_key not in selected:
                continue
            score, matched = np.nan, None
            if bag.is_eligible:
                vec, matched = encode(bag, encoder, vocabulary, device)
                score = float(vec @ coef + intercept)
                if not np.isfinite(score):
                    raise ValueError(f"Nonfinite external score for {bag.bag_key}")
            rows.append(dict(bag_key=bag.bag_key, n_cells=bag.n_cells, n_model_genes_measured=matched,
                             s_bar=score, is_abstained=not bag.is_eligible, bag_status=bag.bag_status))
        print(lineage, len(rows), flush=True)
    scores = pd.DataFrame(rows)
    if set(scores.bag_key) != selected:
        raise ValueError("Incomplete primary external roster")
    data = roster.merge(scores, on="bag_key", validate="one_to_one")
    if (data.is_m2_eligible == data.is_abstained).any():
        raise ValueError("External eligibility differs from the archived roster")
    data = data.assign(protocol="JointDev", model_name=METHOD, representation=REP, p_T=expit(data.s_bar))
    data.to_parquet(OUT / "external_predictions.parquet", index=False)
    summarize(data).to_csv(OUT / "external_metrics.csv", index=False)
    comparisons = []
    for (rep, lin), ref in main.groupby(["representation", "lineage"]):
        result = compare_c1_c3_delta_auroc(
            data[data.lineage == lin], ref, comparison_id="post_freeze_hf", method_a_name=METHOD,
            method_b_name=f"PairedBgMIL/{rep}", lineage=lin, run_swap_permutation=False,
            seed_tokens=("convergebio", rep, lin),
        )
        comparisons.append(result.to_dict())
    pd.DataFrame(comparisons).to_json(OUT / "common_lesions.json", orient="records", indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["development", "external"])
    parser.add_argument("--device", choices=["cpu", "xpu", "cuda"], default="cpu")
    args = parser.parse_args()
    assert_stage_sandbox_active("M4_TIER0_TIER1" if args.action == "development" else "M6", repo_root=ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    encoder, vocabulary = load_encoder(args.device)
    run = development if args.action == "development" else external
    run(encoder, vocabulary, args.device)

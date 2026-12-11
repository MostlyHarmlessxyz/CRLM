"""JointDev/PCA background-loss ablation with shared initialization and dropout."""
import argparse
import json
import os
import socket
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse
import torch
from sklearn.metrics import roc_auc_score

from crlm_v2.encoders.fold_pca import BagExpressionInput, FoldPCAEncoder, load_lineage_bags_from_m1_m2
from crlm_v2.infra.determinism import make_numpy_rng, make_torch_rng
from crlm_v2.models.fit_operator import (
    DEFAULT_TRAIN_STEPS, HyperparamGamma, _bag_meta, _draw_per_gamma_dropout_mask, _train_model_on_packed_fold,
    compute_oof_matched_sensitivity_threshold,
)
from crlm_v2.models.paired_bg_mil import build_mil_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/supplement_20261204/ablation"
SEEDS = (1, 2, 3)
LINEAGES = ("T_NK", "Myeloid", "B_Plasma")
ARMS = ("background", "no_background")
ID = ["bag_key", "cohort_id", "donor_uid", "tissue_type", "lesion_uid"]


@dataclass(frozen=True)
class PairedSeedGamma(HyperparamGamma):
    seed: int

    def tag(self) -> str:
        # The production trainer uses this string for both weight and dropout RNGs.
        return f"shared_seed_{self.seed}"


def external_roster(lineage):
    staging = ROOT / "artifacts/m6_unsealed_staging/primary"
    idx = pd.read_parquet(staging / "m6_external_bags_index.parquet")
    metadata = [*ID, "lineage", "protocol", "representation", "model_name", "organ_code",
                "is_m2_eligible", "is_abstained", "is_traceable_unique", "is_nonmet_315534_pt",
                "stimulation_condition"]
    hist = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet", columns=metadata)
    hist = hist[(hist.protocol == "JointDev") & (hist.representation == "PCA-32")
                & (hist.model_name == "PairedBgMIL") & (hist.lineage == lineage)]
    selected = hist[hist.cohort_id.isin(["GSE315534", "GSE225857", "E-MTAB-11536"])
                    & hist.is_traceable_unique & ~hist.is_nonmet_315534_pt
                    & (hist.stimulation_condition == "unstimulated")]
    paths = idx[idx.lineage == lineage].set_index("bag_key")
    roster = selected[ID + ["organ_code", "is_m2_eligible", "is_abstained"]].copy()
    bags = {}
    for row in roster[roster.is_m2_eligible].itertuples(index=False):
        item = paths.loc[row.bag_key]
        meta = json.loads((ROOT / item.meta_rel_path).read_text())
        if meta["bag_key"] != row.bag_key or meta["cohort_id"] != row.cohort_id:
            raise ValueError(f"External bag identity mismatch: {row.bag_key}")
        bags[row.bag_key] = BagExpressionInput(
            cohort_id=row.cohort_id, donor_uid=row.donor_uid, tissue_type=row.tissue_type,
            lesion_uid=row.lesion_uid, library_uid=item.library_uid, lineage=lineage,
            barcodes=np.asarray(meta["barcodes"]), genes=np.asarray(meta["genes"]),
            matrix=scipy.sparse.load_npz(ROOT / item.matrix_rel_path).tocsr(),
            value_scale=meta["value_scale"], measured_genes=frozenset(meta["measured_genes"]),
            is_eligible=True, bag_status=item.bag_status, mask_sha256=item.mask_sha256,
        )
    return roster, bags


def embedding(encoder, bag):
    result = encoder.transform_bag(bag, return_z_observed=False)
    return result.embeddings if result.gate_passed else None


def run(lineage):
    out = OUT / lineage
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CRLM_FIREWALL_LOG"] = str(out / "access.jsonl")
    bundle = ROOT / "artifacts/m5/deployed_models/JointDev/PCA-32/PairedBgMIL" / lineage
    manifest = json.loads((bundle / "bundle_manifest.json").read_text())
    oof = pd.DataFrame(manifest["oof_predictions"])[ID + ["inner_val_fold", "lesion_weight"]]
    dev, _ = load_lineage_bags_from_m1_m2(ROOT, lineage=lineage)
    dev = sorted(dev, key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key))
    roster, external = external_roster(lineage)
    if set(oof.bag_key) != {b.bag_key for b in dev}:
        raise ValueError("Frozen development roster differs from eligible M2 bags")
    scored = []
    for member in manifest["members"]:
        fold = member["fold_idx"]
        train_donors = set(member["train_donors"])
        train = [b for b in dev if b.donor_uid in train_donors]
        val = [b for b in dev if b.donor_uid not in train_donors]
        if {b.bag_key for b in val} != set(oof.loc[oof.inner_val_fold == fold, "bag_key"]):
            raise ValueError(f"Held-out donors differ from frozen member {fold}")
        enc = FoldPCAEncoder.load_npz(bundle / member["pca_file"], repo_root=ROOT, stage="M5_FREEZE")
        if enc.train_axis_sha256 != member["train_axis_sha256"]:
            raise ValueError("Member PCA axis mismatch")
        blocks = [embedding(enc, b) for b in train]
        if any(block is None for block in blocks):
            raise ValueError("Training PCA rejected an eligible training bag")
        bounds = np.cumsum([0] + [len(b) for b in blocks]).tolist()
        x = np.concatenate(blocks)
        xt = torch.from_numpy(x).to("cuda")
        eval_inputs = {}
        for pool, collection in [("dev_oof", val), ("ext_e1", external.values())]:
            for b in collection:
                block = embedding(enc, b)
                eval_inputs[pool, b.bag_key] = None if block is None else torch.from_numpy(block).to("cuda")
        for seed in SEEDS:
            full = PairedSeedGamma(**manifest["gamma_star"], seed=seed)
            ablated = replace(full, lambda_shift=0.0, lambda_hinge=0.0, lambda_excess=0.0)
            for arm, gamma in zip(ARMS, (full, ablated)):
                model, _, _ = _train_model_on_packed_fold(
                    model_name="PairedBgMIL", representation="PCA-32", fold_idx=fold, gamma=gamma,
                    train_axis_sha256=enc.train_axis_sha256, in_dim=member["in_dim"], train_x_packed=x,
                    train_bag_slices=list(zip(bounds, bounds[1:])), train_metas=[_bag_meta(b) for b in train],
                    n_steps=DEFAULT_TRAIN_STEPS, train_device="cuda", preloaded_x_tensor=xt,
                    proj_dim=member["proj_dim"], attn_dim=member["attn_dim"], dropout=member["dropout"],
                )
                model = model.to("cuda").eval()
                with torch.inference_mode():
                    for (pool, key), block in eval_inputs.items():
                        score = np.nan if block is None else float(model.forward_single_bag(block)[0].cpu())
                        scored.append((pool, key, fold, seed, arm, score))
            print(f"{lineage} fold {fold} paired seed {seed} complete", flush=True)
    frame = pd.DataFrame(scored, columns=["pool", "bag_key", "member", "seed", "arm", "score"])
    frame.to_parquet(out / "member_scores.parquet", index=False)
    val = frame[frame.pool == "dev_oof"].merge(oof, on="bag_key", validate="many_to_one")
    if (val.member != val.inner_val_fold).any() or not np.isfinite(val.score).all() or len(val) != len(oof)*6:
        raise ValueError("Incomplete or misassigned development OOF scores")
    val.to_parquet(out / "oof.parquet", index=False)
    collected = []
    for (seed, arm), rows in val.groupby(["seed", "arm"]):
        threshold, _ = compute_oof_matched_sensitivity_threshold(
            rows.score.to_numpy(), (rows.tissue_type == "LM").to_numpy(), rows.lesion_weight.to_numpy())
        subset = frame[(frame.pool == "ext_e1") & (frame.seed == seed) & (frame.arm == arm)]
        by_bag = subset.groupby("bag_key").score.agg(["count", "mean"])
        if len(subset) != len(external)*5:
            raise ValueError("Incomplete external member coverage")
        # Frozen predictions abstain if any member cannot project the input.
        scored_roster = roster.merge(by_bag, on="bag_key", how="left", validate="one_to_one")
        scored_roster["score"] = scored_roster["mean"].where(scored_roster["count"] == 5)
        if not scored_roster.score.isna().equals(scored_roster.is_abstained):
            raise ValueError("PCA coverage differs from the frozen primary external roster")
        collected.append(scored_roster[ID + ["organ_code", "score"]].assign(seed=seed, arm=arm, tau75=threshold))
    predictions = pd.concat(collected, ignore_index=True)
    predictions.to_parquet(out / "external.parquet", index=False)
    rows = []
    for (seed, arm), d in predictions.groupby(["seed", "arm"]):
        m = metrics(d)
        rows.append(dict(lineage=lineage, seed=seed, arm=arm, **m))
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(),
        physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=torch.__version__, members=len(manifest["members"]),
        n_steps=DEFAULT_TRAIN_STEPS, seeds=SEEDS, gamma=manifest["gamma_star"]), indent=2) + "\n")


def metrics(d):
    tau75 = d.tau75.iloc[0]
    lesion = d.dropna(subset=["score"]).groupby(["donor_uid","tissue_type","organ_code","lesion_uid"],
                                                as_index=False).score.mean()
    tum = lesion[lesion.tissue_type.isin(["PT","LM"])].copy()
    n_les = tum.groupby(["donor_uid","tissue_type"]).score.transform("size")
    n_tis = tum.groupby("donor_uid").tissue_type.transform("nunique")
    w = 1/(n_les*n_tis)
    lm = tum.tissue_type == "LM"
    auc = roc_auc_score(lm, tum.score, sample_weight=w)
    norm = lesion[~lesion.tissue_type.isin(["PT","LM"])].groupby(["donor_uid","organ_code"]).score.mean()
    donor_max = norm.groupby("donor_uid").max()
    result = dict(auroc=auc, tau75=tau75, n_tumor_donors=tum.donor_uid.nunique(),
                  n_normal_donors=len(donor_max), n_scored=int(d.score.notna().sum()), n_total=len(d))
    for key, threshold in [("zero", 0.0), ("sens75", tau75)]:
        result[f"lm_sens_{key}"] = np.average(tum.loc[lm, "score"] >= threshold, weights=w[lm])
        result[f"pt_spec_{key}"] = np.average(tum.loc[~lm, "score"] < threshold, weights=w[~lm])
        result[f"normal_any_pos_{key}"] = (donor_max >= threshold).mean()
        result[f"normal_any_pos_n_{key}"] = (donor_max >= threshold).sum()
    return result


def bootstrap_metrics(scores, counts, donors):
    lesions = scores.dropna(subset=["score"]).groupby(
        ["donor_uid", "tissue_type", "organ_code", "lesion_uid"], as_index=False).score.mean()
    tumor = lesions[lesions.tissue_type.isin(["PT", "LM"])]
    per_tissue = tumor.groupby(["donor_uid", "tissue_type"]).score.transform("size")
    tissues = tumor.groupby("donor_uid").tissue_type.transform("nunique")
    weights = counts[:, donors.get_indexer(tumor.donor_uid)] / (tissues * per_tissue).to_numpy()
    positive = (tumor.tissue_type == "LM").to_numpy()
    p, n = tumor.score.to_numpy()[positive], tumor.score.to_numpy()[~positive]
    win = (p[:, None] > n[None, :]) + 0.5 * (p[:, None] == n[None, :])
    pw, nw = weights[:, positive], weights[:, ~positive]
    # One draw of each donor supplies all lesions, both arms, all seeds and all lineages.
    normal = lesions[~lesions.tissue_type.isin(["PT", "LM"])]
    max_normal = normal.groupby(["donor_uid", "organ_code"]).score.mean().groupby("donor_uid").max()
    normal_weights = counts[:, donors.get_indexer(max_normal.index)]
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((pw @ win) * nw).sum(axis=1) / (pw.sum(axis=1) * nw.sum(axis=1))
        sens = (pw @ (p >= 0)) / pw.sum(axis=1)
        fp = (normal_weights @ (max_normal >= 0).to_numpy()) / normal_weights.sum(axis=1)
    return np.stack((auc, sens, fp), axis=1)


def paired_bootstrap(results, n_boot=10000):
    all_predictions = pd.concat([
        pd.read_parquet(OUT / lineage / "external.parquet").assign(lineage=lineage) for lineage in LINEAGES])
    eligible = all_predictions.dropna(subset=["score"])
    subjects = eligible[["cohort_id", "donor_uid"]].drop_duplicates().sort_values(["cohort_id", "donor_uid"])
    donors = pd.Index(subjects.donor_uid)
    if not donors.is_unique:
        raise ValueError("Donor identifier must be unique across external source cohorts")
    counts = np.ones((n_boot + 1, len(donors)), dtype=int)
    rng = make_numpy_rng("supp_matched_seed_ablation_ext_e1")
    for _, source in subjects.groupby("cohort_id"):
        idx = donors.get_indexer(source.donor_uid)
        counts[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), size=n_boot)
    deltas = {}
    for lineage in LINEAGES:
        paired = []
        for seed in SEEDS:
            sub = eligible[(eligible.lineage == lineage) & (eligible.seed == seed)]
            fitted = [bootstrap_metrics(sub[sub.arm == arm], counts, donors) for arm in ARMS]
            paired.append(fitted[0] - fitted[1])
        deltas[lineage] = np.mean(paired, axis=0)
    deltas["MACRO_3"] = np.mean(list(deltas.values()), axis=0)
    rows = []
    keys = ["auroc", "lm_sens_zero", "normal_any_pos_zero"]
    for lineage, values in deltas.items():
        for col, key in enumerate(keys):
            expected = results.loc[lineage, key].mean()
            observed = values[0, col]
            if not np.isclose(observed, expected, atol=1e-12):
                raise ValueError(f"Unresampled bootstrap estimand differs for {lineage}/{key}")
            valid = values[1:, col]
            valid = valid[np.isfinite(valid)]
            low, high = np.quantile(valid, [0.025, 0.975])
            rows.append(dict(lineage=lineage, metric=key, mean_paired_delta=observed,
                             donor_ci_low=low, donor_ci_high=high, usable_draws=len(valid), draws=n_boot))
    pd.DataFrame(rows).to_csv(OUT / "donor_uncertainty.csv", index=False)


def combine():
    results = pd.concat([pd.read_csv(OUT / lineage / "metrics.csv") for lineage in LINEAGES],
                        ignore_index=True)
    values = ["auroc", "lm_sens_zero", "pt_spec_zero", "normal_any_pos_zero",
              "lm_sens_sens75", "pt_spec_sens75", "normal_any_pos_sens75"]
    if results.duplicated(["lineage", "seed", "arm"]).any() or len(results) != 18:
        raise ValueError("Expected three lineages × three paired seeds × two arms")
    macro = results.groupby(["seed", "arm"])[values].mean().reset_index().assign(lineage="MACRO_3")
    all_scores = pd.concat([results, macro], ignore_index=True)
    all_scores.to_csv(OUT / "scores.csv", index=False)
    keyed = all_scores.set_index(["lineage", "seed", "arm"])[values]
    delta = keyed.xs("background", level="arm") - keyed.xs("no_background", level="arm")
    delta.to_csv(OUT / "paired_differences.csv")
    paired_bootstrap(delta)


def verify_rng():
    checked = 0
    for lineage in LINEAGES:
        path = ROOT / "artifacts/m5/deployed_models/JointDev/PCA-32/PairedBgMIL" / lineage
        manifest = json.loads((path / "bundle_manifest.json").read_text())
        for member in manifest["members"]:
            initial_heads = []
            for seed in SEEDS:
                full = PairedSeedGamma(**manifest["gamma_star"], seed=seed)
                no_bg = replace(full, lambda_shift=0., lambda_hinge=0., lambda_excess=0.)
                states, masks = [], []
                for gamma in (full, no_bg):
                    tokens = ("PCA-32", member["fold_idx"], gamma.tag(), member["train_axis_sha256"])
                    states.append(build_mil_model("PairedBgMIL", in_dim=member["in_dim"],
                        proj_dim=member["proj_dim"], attn_dim=member["attn_dim"],
                        dropout=member["dropout"], seed_tokens=tokens).state_dict())
                    gen = make_torch_rng("cpu", "torch_init", "train_dropout", *tokens)
                    masks.append(_draw_per_gamma_dropout_mask(50, member["attn_dim"], member["dropout"], gen,
                                                              torch.device("cpu")))
                if not all(torch.equal(a, states[1][k]) for k, a in states[0].items()) or not torch.equal(*masks):
                    raise ValueError("Paired arms use different initial states or dropout draws")
                head = states[0]["head.weight"]
                if any(torch.equal(head, previous) for previous in initial_heads):
                    raise ValueError("Seeds yield duplicate initial heads")
                initial_heads.append(head)
                checked += 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paired_rng_check.json").write_text(json.dumps(dict(
        paired_member_seed_conditions=checked, all_initial_parameter_tensors_equal_within_pair=True,
        initial_dropout_probe_equal_within_pair=True, initial_heads_distinct_across_seeds=True), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=(*LINEAGES, "combine", "verify_rng"))
    target = parser.parse_args().target
    if target == "combine":
        combine()
    elif target == "verify_rng":
        verify_rng()
    else:
        run(target)

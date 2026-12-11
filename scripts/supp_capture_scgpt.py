"""Paired physical-capture vs specimen-QC evaluation of frozen JointDev/scGPT heads."""

import argparse
import json
import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from crlm_v2.cli.predict_cli import load_predictor_bundle
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.evaluation.method_comparisons import compare_c1_c3_delta_auroc
from crlm_v2.evaluation.metrics_eight_dims import compute_eight_dim_metrics
from crlm_v2.infra.determinism import configure_deterministic_fp32
from supp_capture_qc import ARMS, CANONICAL_LINEAGES, COHORT, METRIC_COLUMNS, decision_changes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/extension_20261204/capture_scgpt"
ARCHIVE = ROOT / "artifacts/m6_unsealed_staging/primary"
ID = ["bag_key", "model_name", "lineage", "donor_uid", "lesion_uid", "tissue_type", "library_uid"]
SCORES = ["is_m2_eligible", "is_abstained", "abstain_reason", "s_bar", "p_T", "y_hat_0", "y_hat_sens75"]


def archive_predictions(rep):
    pred = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet")
    return pred[(pred.cohort_id == COHORT) & pred.is_traceable_unique &
                (pred.protocol == "JointDev") & (pred.representation == rep)].copy()


def archived_bags(lineage, keys):
    index = pd.read_parquet(ARCHIVE / "m6_external_bags_index.parquet")
    for row in index[(index.lineage == lineage) & index.bag_key.isin(keys)].itertuples(index=False):
        meta = json.loads((ROOT / row.meta_rel_path).read_text())
        bag = BagExpressionInput(
            cohort_id=row.cohort_id, donor_uid=row.donor_uid, tissue_type=row.tissue_type,
            lesion_uid=row.lesion_uid, library_uid=row.library_uid, lineage=lineage,
            barcodes=np.asarray(meta["barcodes"]), genes=np.asarray(meta["genes"]),
            matrix=sp.load_npz(ROOT / row.matrix_rel_path).tocsr(), value_scale=meta["value_scale"],
            measured_genes=frozenset(meta["measured_genes"]), is_eligible=bool(row.is_eligible),
            bag_status=row.bag_status, mask_sha256=row.mask_sha256,
        )
        if bag.bag_key != row.bag_key or bag.bag_key != meta["bag_key"]:
            raise ValueError(f"Archive identity mismatch at {row.meta_rel_path}")
        yield bag


def compare_replay(recomputed, archive):
    pair = recomputed.merge(archive[ID + SCORES], on=ID, validate="one_to_one",
                            how="outer", indicator=True, suffixes=("_replay", "_archive"))
    if not pair._merge.eq("both").all():
        raise ValueError("Replay and archived inputs have different specimen sets")
    for col in ("is_m2_eligible", "is_abstained", "abstain_reason", "y_hat_0", "y_hat_sens75"):
        left, right = pair[f"{col}_replay"], pair[f"{col}_archive"]
        if not (left.eq(right) | (left.isna() & right.isna())).all():
            raise ValueError(f"Archive replay changed {col}")
    for col in ("s_bar", "p_T"):
        np.testing.assert_allclose(pair[f"{col}_replay"], pair[f"{col}_archive"],
                                   atol=1e-5, rtol=0, equal_nan=True)
    return float((pair.s_bar_replay - pair.s_bar_archive).abs().max())


def score(mode, requested_lineages):
    torch.set_num_threads(2)
    precision = configure_deterministic_fp32()
    encoder = ScGPTDeterministicEncoder.from_pretrained_dir(
        ROOT / "artifacts/v2_cache/pretrained/scgpt_human", device="cuda", stage="M6", repo_root=ROOT,
    )
    (OUT / "runtime.json").write_text(json.dumps({
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": str(torch.__version__), "precision": precision,
        "checkpoint": "scgpt_human", "bundle_protocol": "JointDev",
    }, indent=2) + "\n")
    archive = archive_predictions("scGPT-512")
    identity = json.loads((ROOT / "artifacts/m0/external_feasibility_gate.json").read_text())[
        "gse225857_identity_audit"]["code_classifications"]
    for lin in requested_lineages:
        expected = archive[archive.lineage == lin]
        if mode == "archive":
            bags = archived_bags(lin, expected.bag_key)
        else:
            compare_replay(pd.read_parquet(OUT / f"archive_{lin}.parquet"), expected)
            from three_source_data import load_capture_bags
            bags = load_capture_bags(lin)
        models = {}
        for arm in ARMS:
            bundle = ROOT / "artifacts/m5/deployed_models/JointDev/scGPT-512" / arm / lin
            model, manifest = load_predictor_bundle(bundle, stage="M6", repo_root=ROOT)
            pins = {"scgpt_ckpt_sha256": encoder.ckpt_sha256, "scgpt_args_sha256": encoder.args_sha256,
                    "scgpt_vocab_sha256": encoder.vocab_sha256,
                    "scgpt_representation_spec_sha256": encoder.representation_spec_sha256()}
            if any(manifest[key] != value for key, value in pins.items()):
                raise ValueError(f"{arm}/{lin}: pretrained encoder differs from frozen model")
            models[arm] = model
        rows = []
        for bag in bags:
            if mode == "archive":
                specimen_code = bag.donor_uid.removeprefix(f"{COHORT}::")
                record = identity[specimen_code]
                if record["classification"] != "TRACEABLE_UNIQUE":
                    raise ValueError(f"Unresolved archived donor {specimen_code}")
                clinical_donor = f"{COHORT}::{record['clinical_patient_id']}"
            else:
                clinical_donor = bag.donor_uid
            cache_dir = ARCHIVE.parent / "extension_capture_scgpt_cache" / mode / bag.bag_key.replace("::", "__")
            cache = LazyMmapEmbeddingCache(cache_dir, stage="M6", repo_root=ROOT)
            for arm, model in models.items():
                p = model.predict_bag(bag, scgpt_encoder=encoder, mmap_cache=cache, compute_gene_attribution=False)
                rows.append({"bag_key": bag.bag_key, "model_name": arm, "lineage": lin,
                             "donor_uid": clinical_donor, "lesion_uid": bag.lesion_uid,
                             "library_uid": bag.library_uid, "tissue_type": bag.tissue_type,
                             "n_pure_cells": len(bag.barcodes), "is_m2_eligible": bag.is_eligible,
                             **{col: getattr(p, col) for col in SCORES if col != "is_m2_eligible"}})
            print(f"{mode} {lin}: {len(rows)//len(ARMS)} specimens", flush=True)
        computed = pd.DataFrame(rows)
        if len(computed) != 33 * len(ARMS) or set(computed.bag_key) != set(expected.bag_key):
            raise ValueError(f"Incomplete or extra {mode} observations for {lin}")
        if mode == "archive":
            print(f"{lin}: maximum archive score difference {compare_replay(computed, expected):.9g}", flush=True)
        computed.to_parquet(OUT / f"{mode}_{lin}.parquet", index=False)


def summarize():
    archives = {rep: archive_predictions(rep) for rep in ("scGPT-512", "PCA-32")}
    cohort = archives["scGPT-512"]
    replay = pd.concat([pd.read_parquet(OUT / f"archive_{lin}.parquet") for lin in CANONICAL_LINEAGES])
    capture = pd.concat([pd.read_parquet(OUT / f"physical_capture_{lin}.parquet") for lin in CANONICAL_LINEAGES])
    parity = [{"lineage": lin, "n_rows": len(part), "max_abs_replay_score_delta": compare_replay(
        part, cohort[cohort.lineage == lin])} for lin, part in replay.groupby("lineage")]
    pd.DataFrame(parity).to_csv(OUT / "archive_replay.csv", index=False)
    matched = capture.merge(cohort[ID + SCORES], on=ID, validate="one_to_one", suffixes=("_capture", "_archive"))
    matched["delta_score"] = matched.s_bar_capture - matched.s_bar_archive
    matched.to_csv(OUT / "paired_predictions.csv", index=False)
    decision_changes(matched).to_csv(OUT / "decision_changes.csv", index=False)
    old_scored = ~matched.is_abstained_archive
    new_scored = ~matched.is_abstained_capture
    common = old_scored & new_scored
    events = {
        "newly_scored": ~old_scored & new_scored,
        "lost_score": old_scored & ~new_scored,
        "zero_threshold_flip": common & matched.y_hat_0_archive.ne(matched.y_hat_0_capture),
        "sens75_threshold_flip": common & matched.y_hat_sens75_archive.ne(matched.y_hat_sens75_capture),
    }
    changes = pd.concat([matched.loc[mask].assign(change=event) for event, mask in events.items()])
    changes.sort_values(["lineage", "model_name", "donor_uid", "library_uid", "change"]).to_csv(
        OUT / "specimen_changes.csv", index=False)
    pipeline = ROOT / "artifacts/supplement_20261204/capture_qc/paired_predictions.csv"
    pca = pd.read_csv(pipeline).rename(columns={f"{col}_capture": col for col in SCORES})
    sensitivity = {rep: archives[rep].drop(columns=SCORES).merge(frame[ID + SCORES], on=ID, validate="one_to_one")
                   for rep, frame in (("scGPT-512", capture), ("PCA-32", pca))}
    metrics, rejections, comparisons = [], [], []
    for mode, frames in (("archive", archives), ("physical_capture", sensitivity)):
        for (arm, lin), part in frames["scGPT-512"].groupby(["model_name", "lineage"]):
            other = frames["PCA-32"]
            metrics.append({"preprocessing": mode, **compute_eight_dim_metrics(
                part, cohort_id=COHORT, lineage=lin, model_name=arm, representation="scGPT-512", n_boot=0)})
            reasons = part.loc[part.is_abstained, "abstain_reason"].value_counts()
            rejections.extend({"preprocessing": mode, "model_name": arm, "lineage": lin, "reason": reason,
                               "n_bags": int(count)} for reason, count in reasons.items())
            comp = compare_c1_c3_delta_auroc(
                other[(other.model_name == arm) & (other.lineage == lin)], part, comparison_id="PCA_minus_scGPT",
                method_a_name="PCA-32", method_b_name="scGPT-512", lineage=lin, cohort_scope=COHORT,
                run_swap_permutation=False, seed_tokens=("capture_scgpt", arm, lin))
            comparisons.append({"preprocessing": mode, "model_name": arm, **comp.to_dict()})
    pd.DataFrame(metrics)[METRIC_COLUMNS].to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(rejections).to_csv(OUT / "rejection_reasons.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "common_lesion_aurocs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["archive", "physical_capture", "summarize"])
    parser.add_argument("--lineage", action="append", choices=CANONICAL_LINEAGES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["CRLM_FIREWALL_LOG"] = str(OUT / "firewall_access.jsonl")
    if args.mode == "summarize":
        summarize()
    else:
        score(args.mode, args.lineage or CANONICAL_LINEAGES)

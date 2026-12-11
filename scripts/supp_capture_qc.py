"""GSE225857 physical-capture sensitivity with the frozen JointDev/PCA models."""

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from crlm_v2.cli.predict_cli import load_predictor_bundle
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.evaluation.metrics_eight_dims import compute_eight_dim_metrics
from crlm_v2.infra.firewall import guarded_open
from crlm_v2.io.hgnc_aligner import HGNCAligner, align_library_to_hgnc
from crlm_v2.io.library_mask import compute_library_mask
from crlm_v2.io.readers import RawLibraryData, _match_header_barcodes
from crlm_v2.qc.library_qc import LibraryQCConfig, run_library_qc
from crlm_v2.qc.lineage_gate_m2 import (
    BAG_STATUS_LOW_CELL_COUNT, CANONICAL_LINEAGES, load_frozen_lineage_gate_config,
    load_gate_axis_genes, run_m2_lineage_gate,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/supplement_20261204/capture_qc"
COHORT = "GSE225857"
ASSAYS = ("GSM7058754_immune", "GSM7058755_non_immune")
ORGANS = {"CCL": "PT", "CCT": "PT", "LCL": "LM", "LCT": "LM",
          "CNL": "NC", "LNL": "NL", "PBL": "PBMC"}
ARMS = ("PairedBgMIL", "Paired-ABMIL-MatchedBgAblation", "MeanPool-Linear", "Paired-ABMIL")
METRIC_COLUMNS = [
    "preprocessing", "cohort_id", "lineage", "model_name", "representation",
    "n_bags_m2_total", "n_bags_eligible", "n_bags_predicted", "coverage_end_to_end",
    "weighted_auroc", "weighted_ap", "task_b_n_pair", "task_b_wins", "task_b_ties",
    "task_b_losses", "weighted_sens_at_0", "weighted_spec_at_0", "weighted_sens_at_sens75",
    "weighted_spec_at_sens75", "weighted_brier", "n_norm_donors", "norm_donor_any_pos_cnt_at_0",
    "norm_donor_any_pos_cnt_at_sens75", "n_quartet", "quartet_abs_bg_ratio",
]


def read_source(assay, roster):
    folder = ROOT / "data/raw/vault_external" / COHORT
    with guarded_open(folder / f"{assay}_meta.txt.gz", "rb", stage="M6") as raw:
        meta = pd.read_csv(raw, compression="gzip", sep="\t",
                           usecols=["Unnamed: 0", "patients", "organs", "batch", "sampletag"])
    meta = meta.rename(columns={"Unnamed: 0": "barcode"})
    meta["tissue_type"] = meta["organs"].map(ORGANS)
    if meta.tissue_type.isna().any() or meta.groupby("sampletag")["organs"].nunique().max() != 1:
        raise ValueError(f"Unresolved sample-tag routing in {assay}")
    meta["capture"] = meta.batch
    if assay == "GSM7058755_non_immune":
        for code in meta.patients.unique():
            cnsa = roster[code]["cnsa_nonimmune_cartridges"]
            if len(cnsa) != 1 or cnsa != roster[code]["github_nonimmune_cartridges"]:
                raise ValueError(f"Nonimmune capture is not uniquely resolved for {code}")
            meta.loc[meta.patients == code, "capture"] = cnsa[0]
    else:
        for code, part in meta.groupby("patients"):
            if set(part.capture) != set(roster[code]["cnsa_immune_cartridges"]):
                raise ValueError(f"GEO/CNSA capture mismatch for {code}")

    # Each count row is one gene across the whole assay. Keep only its nonzero entries.
    data, indices, indptr, genes = [], [], [0], []
    with guarded_open(folder / f"{assay}_counts.txt.gz", "rb", stage="M6") as raw:
        with gzip.GzipFile(fileobj=raw) as f:
            header = [s.strip(b'"').decode() for s in f.readline().rstrip().split(b"\t")[1:]]
            matches, positions = _match_header_barcodes(header, meta.barcode.tolist())
            if len(header) != len(meta):
                raise ValueError(f"Incomplete deposited barcode roster in {assay}")
            meta["column"] = [positions[matches[bc]] for bc in meta.barcode]
            for row in f:
                gene, values = row.split(b"\t", 1)
                counts = np.fromstring(values, sep="\t", dtype=np.int32)
                if len(counts) != len(meta) or counts.min() < 0:
                    raise ValueError(f"Invalid count row in {assay}: {gene}")
                nz = np.flatnonzero(counts).astype(np.int32)
                data.append(counts[nz])
                indices.append(nz)
                indptr.append(indptr[-1] + len(nz))
                genes.append(gene.strip(b'"').decode())
    matrix = sp.csr_matrix((np.concatenate(data), np.concatenate(indices), indptr),
                           shape=(len(genes), len(meta))).T.tocsr()
    return meta, np.asarray(genes, dtype=object), matrix


def score_capture(part, matrix, genes, assay, donor, aligner, axis, gate, models, old_meta):
    capture = part.capture.iat[0]
    code = part.patients.iat[0]
    uid = f"{COHORT}::{code}::{assay}::{capture}"
    raw = RawLibraryData(COHORT, donor, "multiplexed", uid, uid, part.barcode.to_numpy(),
                         genes, genes, matrix[part.column.to_numpy()], "raw_counts", False, "pooled_csv")
    lib = align_library_to_hgnc(raw, aligner)
    mask = compute_library_mask(lib)
    qc = run_library_qc(lib, mask, gate_axis_genes=axis, config=LibraryQCConfig(
        apply_mt_filter=any(g.startswith("MT-") for g in mask.measured_genes),
        mt_pct_max=20., scrublet_enabled=True,
        min_gate_axis_coverage=gate["normalization"]["min_gate_axis_coverage"],
    ))
    m2 = run_m2_lineage_gate(lib, mask, qc, gate_axis_genes=axis, gate_cfg=gate)
    qc_row = {"capture_uid": uid, "assay": assay, "donor_uid": donor, "organs": ",".join(sorted(part.organs.unique())),
              "n_raw": len(part), "n_pbmc": int((part.tissue_type == "PBMC").sum()), "n_qc_pass": qc.n_qc_pass,
              "n_measured_genes": mask.n_measured_genes, "gate_axis_coverage": qc.gate_axis_cov,
              "scrublet_status": qc.scrublet_status, "scrublet_seed": qc.scrublet_seed32,
              **{f"n_{k}": v for k, v in qc.qc_fate_counts.items()}}
    rows = []
    minimum = gate["steps"]["step4_purity_margin"]["min_pure_bag_cells"]
    tissues = part.tissue_type.to_numpy()
    for tissue in sorted(set(tissues) - {"PBMC"}):
        specimen = tissues == tissue
        batch, = part.loc[specimen, "batch"].unique()
        library = f"{COHORT}::{code}::{assay}::{batch}::{tissue}"
        lesion = f"{COHORT}::{code}::{tissue}"
        for lin in CANONICAL_LINEAGES:
            summary = m2.bag_summaries[lin]
            idx = summary.pure_cell_indices
            idx = idx[specimen[idx]]
            eligible = len(idx) >= minimum
            status = (BAG_STATUS_LOW_CELL_COUNT if summary.is_eligible and not eligible
                      else summary.bag_status)
            bag = BagExpressionInput(COHORT, donor, tissue, lesion, library, lin, lib.barcodes[idx],
                                     lib.genes, lib.matrix[idx], "raw_counts", mask.measured_genes,
                                     eligible, status, mask.mask_sha256)
            archive = json.loads(old_meta.loc[bag.bag_key].read_text())
            if archive["library_uid"] != library or archive["tissue_type"] != tissue:
                raise ValueError(f"Archive mapping mismatch at {library}")
            old_barcodes = set(archive["barcodes"])
            old_genes = set(archive["measured_genes"])
            if not old_genes.issubset(mask.measured_genes):
                raise ValueError(f"Capture mask omitted a specimen-measured gene at {library}")
            for arm in ARMS:
                pred = models[arm, lin].predict_bag(bag)
                rows.append({"capture_uid": uid, "bag_key": bag.bag_key, "model_name": arm, "lineage": lin,
                             "donor_uid": donor, "lesion_uid": lesion, "library_uid": library, "tissue_type": tissue,
                             "n_specimen_raw": int(specimen.sum()), "n_specimen_qc_pass": int(qc.qc_pass_mask[specimen].sum()),
                             "n_pure_archive": len(old_barcodes), "n_pure_capture": len(idx),
                             "n_pure_shared": len(old_barcodes.intersection(bag.barcodes)),
                             "n_genes_added": mask.n_measured_genes - len(old_genes),
                             "is_m2_eligible": eligible, "is_abstained": pred.is_abstained,
                             "abstain_reason": pred.abstain_reason, "s_bar": pred.s_bar, "p_T": pred.p_T,
                             "y_hat_0": pred.y_hat_0, "y_hat_sens75": pred.y_hat_sens75})
    return rows, qc_row


def decision_changes(matched):
    rows = []
    for (arm, lin), part in matched.groupby(["model_name", "lineage"]):
        old = ~part.is_abstained_archive
        new = ~part.is_abstained_capture
        common = part.loc[old & new]
        rows.append({
            "model_name": arm, "lineage": lin, "n_specimens": len(part),
            "n_archive_scored": int(old.sum()), "n_capture_scored": int(new.sum()),
            "n_gained": int((~old & new).sum()), "n_lost": int((old & ~new).sum()),
            "n_common_scored": len(common), "max_abs_delta_score": common.delta_score.abs().max(),
            "n_zero_threshold_flips_common": int((common.y_hat_0_archive != common.y_hat_0_capture).sum()),
            "n_sens75_threshold_flips_common": int((common.y_hat_sens75_archive != common.y_hat_sens75_capture).sum()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "xpu", "cuda"], default="cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["CRLM_FIREWALL_LOG"] = str(OUT / "firewall_access.jsonl")
    torch.set_num_threads(2)
    cfg = ROOT / "configs"
    gate = load_frozen_lineage_gate_config(cfg / "frozen_lineage_gate.yaml", stage="M6")
    axis = load_gate_axis_genes(cfg / "gate_axis_g_gate.txt", stage="M6")
    aligner = HGNCAligner.from_dataframe(pd.read_parquet(cfg / "hgnc_canonical_v2026.parquet"))
    roster = json.loads((ROOT / "artifacts/m0/external_feasibility_gate.json").read_text())[
        "gse225857_identity_audit"]["code_classifications"]
    models = {}
    for arm in ARMS:
        for lin in CANONICAL_LINEAGES:
            bundle = ROOT / "artifacts/m5/deployed_models/JointDev/PCA-32" / arm / lin
            model, _ = load_predictor_bundle(bundle, stage="M6", repo_root=ROOT)
            for member in model.members:
                member.model.to(args.device)
            models[arm, lin] = model
    idx = pd.read_parquet(ROOT / "artifacts/m6_unsealed_staging/primary/m6_external_bags_index.parquet")
    old_meta = idx[idx.cohort_id == COHORT].set_index("bag_key").meta_rel_path.map(lambda p: ROOT / p)
    archive = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet")
    archive = archive[(archive.cohort_id == COHORT) & archive.is_traceable_unique &
                      (archive.protocol == "JointDev") & (archive.representation == "PCA-32")]
    rows, qc_rows = [], []
    for assay in ASSAYS:
        print(f"Reading {assay}", flush=True)
        meta, genes, matrix = read_source(assay, roster)
        for (capture, code), part in meta.groupby(["capture", "patients"], sort=True):
            if roster[code]["classification"] != "TRACEABLE_UNIQUE":
                continue
            donor = f"{COHORT}::{roster[code]['clinical_patient_id']}"
            rr, qq = score_capture(part, matrix, genes, assay, donor, aligner, axis, gate, models, old_meta)
            rows.extend(rr)
            qc_rows.append(qq)
            print(f"{capture}  qc={qq['n_qc_pass']}/{qq['n_raw']}", flush=True)
        del matrix

    computed = pd.DataFrame(rows)
    keys = ["bag_key", "model_name", "lineage", "donor_uid", "lesion_uid", "tissue_type", "library_uid"]
    score_cols = ["s_bar", "p_T", "is_abstained", "is_m2_eligible", "y_hat_0", "y_hat_sens75", "abstain_reason"]
    matched = computed.merge(archive[keys + score_cols], on=keys, how="outer", validate="one_to_one",
                             indicator=True, suffixes=("_capture", "_archive"))
    if not matched._merge.eq("both").all() or len(qc_rows) != 17 or len(matched) != 33 * 3 * len(ARMS):
        raise ValueError("Physical capture predictions and traceable archive have different observation sets")
    matched["delta_score"] = matched.s_bar_capture - matched.s_bar_archive
    matched.drop(columns="_merge").to_csv(OUT / "paired_predictions.csv", index=False)
    decision_changes(matched).to_csv(OUT / "decision_changes.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(OUT / "capture_qc.csv", index=False)
    # Retain archive denominators, tissue routing and frozen decision thresholds for both evaluations.
    alt = archive.drop(columns=score_cols).merge(computed[keys + score_cols], on=keys, validate="one_to_one")
    summaries = []
    for mode, frame in (("archive", archive), ("physical_capture", alt)):
        for (arm, lin), subset in frame.groupby(["model_name", "lineage"]):
            summary = compute_eight_dim_metrics(subset, cohort_id=COHORT, lineage=lin, model_name=arm,
                                                representation="PCA-32", n_boot=0)
            summaries.append({"preprocessing": mode, **summary})
    pd.DataFrame(summaries)[METRIC_COLUMNS].to_csv(OUT / "metrics.csv", index=False)
    print(f"{len(matched)} matched arm × specimen × lineage observations ({args.device})", flush=True)


if __name__ == "__main__":
    main()

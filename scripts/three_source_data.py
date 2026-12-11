"""GSE225857 physical-capture inputs for three-source development."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from crlm_v2.biology.reference_panel_hk import LibraryExpressionMatrix
from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.io.hgnc_aligner import HGNCAligner, align_library_to_hgnc
from crlm_v2.io.library_mask import compute_library_mask
from crlm_v2.io.readers import RawLibraryData
from crlm_v2.qc.library_qc import LibraryQCConfig, run_library_qc
from crlm_v2.qc.lineage_gate_m2 import (
    BAG_STATUS_LOW_CELL_COUNT, CANONICAL_LINEAGES, load_frozen_lineage_gate_config,
    load_gate_axis_genes, run_m2_lineage_gate,
)

ROOT = Path(__file__).resolve().parents[1]
COHORT = "GSE225857"
TRAINING = ROOT / "artifacts/extension_20261204/training"
CAPTURES = TRAINING / "capture_inputs"


def prepare_capture_inputs():
    from supp_capture_qc import ASSAYS, read_source
    CAPTURES.mkdir(parents=True, exist_ok=True)
    os.environ["CRLM_FIREWALL_LOG"] = str(CAPTURES / "firewall_access.jsonl")
    cfg = ROOT / "configs"
    gate = load_frozen_lineage_gate_config(cfg / "frozen_lineage_gate.yaml", stage="M6")
    axis = load_gate_axis_genes(cfg / "gate_axis_g_gate.txt", stage="M6")
    aligner = HGNCAligner.from_dataframe(pd.read_parquet(cfg / "hgnc_canonical_v2026.parquet"))
    roster = json.loads((ROOT / "artifacts/m0/external_feasibility_gate.json").read_text())[
        "gse225857_identity_audit"]["code_classifications"]
    rows = []
    for assay in ASSAYS:
        print(f"Reading {assay}", flush=True)
        meta, genes, matrix = read_source(assay, roster)
        for (capture, code), part in meta.groupby(["capture", "patients"], sort=True):
            if roster[code]["classification"] != "TRACEABLE_UNIQUE":
                continue
            donor = f"{COHORT}::{roster[code]['clinical_patient_id']}"
            uid = f"{COHORT}::{code}::{assay}::{capture}"
            raw = RawLibraryData(COHORT, donor, "multiplexed", uid, uid, part.barcode.to_numpy(),
                                 genes, genes, matrix[part.column.to_numpy()], "raw_counts", False, "pooled_csv")
            aligned = align_library_to_hgnc(raw, aligner)
            mask = compute_library_mask(aligned)
            qc = run_library_qc(aligned, mask, gate_axis_genes=axis, config=LibraryQCConfig(
                apply_mt_filter=any(g.startswith("MT-") for g in mask.measured_genes),
                mt_pct_max=20., scrublet_enabled=True,
                min_gate_axis_coverage=gate["normalization"]["min_gate_axis_coverage"],
            ))
            m2 = run_m2_lineage_gate(aligned, mask, qc, gate_axis_genes=axis, gate_cfg=gate)
            tissues = part.tissue_type.to_numpy()
            for tissue in sorted(set(tissues) - {"PBMC"}):
                specimen = tissues == tissue
                batch, = part.loc[specimen, "batch"].unique()
                library = f"{COHORT}::{code}::{assay}::{batch}::{tissue}"
                lesion = f"{COHORT}::{code}::{tissue}"
                folder = CAPTURES / library.replace("::", "__")
                folder.mkdir(exist_ok=True)
                qc_idx = np.flatnonzero(specimen & qc.qc_pass_mask)
                sp.save_npz(folder / "matrix.npz", aligned.matrix[qc_idx].tocsr())
                details = dict(cohort_id=COHORT, donor_uid=donor, tissue_type=tissue,
                               lesion_uid=lesion, library_uid=library, value_scale="raw_counts",
                               genes=aligned.genes.tolist(), measured_genes=sorted(mask.measured_genes),
                               mask_sha256=mask.mask_sha256, barcodes=aligned.barcodes[qc_idx].tolist())
                (folder / "meta.json").write_text(json.dumps(details))
                indices = {}
                for lineage in CANONICAL_LINEAGES:
                    group = m2.bag_summaries[lineage]
                    pure = group.pure_cell_indices[specimen[group.pure_cell_indices]]
                    positions = np.searchsorted(qc_idx, pure)
                    if not np.array_equal(qc_idx[positions], pure):
                        raise ValueError(f"Pure-cell indices outside QC set for {library}/{lineage}")
                    indices[lineage] = positions
                    eligible = len(pure) >= gate["steps"]["step4_purity_margin"]["min_pure_bag_cells"]
                    status = BAG_STATUS_LOW_CELL_COUNT if group.is_eligible and not eligible else group.bag_status
                    rows.append(dict(capture_uid=uid, folder=folder.name, cohort_id=COHORT, donor_uid=donor,
                                     library_uid=library, lesion_uid=lesion, tissue_type=tissue, lineage=lineage,
                                     n_pure_cells=len(pure), is_eligible=eligible, bag_status=status))
                np.savez(folder / "indices.npz", **indices)
            print(capture, code, qc.n_qc_pass, flush=True)
        del matrix
    idx = pd.DataFrame(rows)
    if (len(idx), idx.capture_uid.nunique(), idx.donor_uid.nunique(), idx.library_uid.nunique()) != (99,17,6,33):
        raise ValueError("Unexpected GSE225857 physical-capture roster")
    existing = pd.read_csv(ROOT / "artifacts/supplement_20261204/capture_qc/paired_predictions.csv")
    old = existing[existing.model_name == "PairedBgMIL"].set_index(["library_uid","lineage"]).sort_index()
    counts = idx.set_index(["library_uid","lineage"]).sort_index().n_pure_cells
    if not counts.index.equals(old.index) or not np.array_equal(counts.to_numpy(), old.n_pure_capture.to_numpy()):
        raise ValueError("Physical capture M2 counts differ from earlier PCA sensitivity")
    idx.to_parquet(CAPTURES / "index.parquet", index=False)
    return idx


def _read_specimen(folder):
    details = json.loads((folder / "meta.json").read_text())
    details["genes"] = np.asarray(details["genes"], dtype=object)
    details["measured_genes"] = frozenset(details["measured_genes"])
    details["barcodes"] = np.asarray(details["barcodes"], dtype=object)
    return details, sp.load_npz(folder / "matrix.npz").tocsr()


def load_capture_bags(lineage, donor_uids=None):
    idx = pd.read_parquet(CAPTURES / "index.parquet")
    selected = idx[idx.lineage == lineage]
    if donor_uids is not None:
        selected = selected[selected.donor_uid.isin(donor_uids)]
    bags = []
    for row in selected.itertuples(index=False):
        folder = CAPTURES / row.folder
        details, matrix = _read_specimen(folder)
        with np.load(folder / "indices.npz") as ind:
            pure = ind[lineage]
        details["barcodes"] = details["barcodes"][pure]
        bags.append(BagExpressionInput(**details, matrix=matrix[pure], lineage=lineage,
                                       is_eligible=bool(row.is_eligible), bag_status=row.bag_status))
    return bags


def load_capture_libraries():
    idx = pd.read_parquet(CAPTURES / "index.parquet").drop_duplicates("library_uid")
    libraries = []
    for row in idx.itertuples(index=False):
        details, matrix = _read_specimen(CAPTURES / row.folder)
        del details["barcodes"], details["mask_sha256"]
        libraries.append(LibraryExpressionMatrix(**details, matrix=matrix))
    return libraries


if __name__ == "__main__":
    prepare_capture_inputs()

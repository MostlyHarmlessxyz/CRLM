"""Donor-level AUROC summaries and post-lock comparison with the GSE164522 author labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from crlm_v2.evaluation.method_comparisons import (
    _batch_auroc_from_donor_counts, _prepare_score_rank_matrices, compare_c1_c3_delta_auroc,
)
from crlm_v2.evaluation.metrics_eight_dims import collapse_predictions_to_lesion_level, compute_eight_dim_metrics
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.models.fit_operator import compute_lesion_weights


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/supplement_20261204"
LINEAGES = ("T_NK", "Myeloid", "B_Plasma")
N_BOOT = 10_000


def bootstrap_counts(data):
    # One draw is shared by all methods and lineages of the protocol.
    donors = data[["donor_uid", "cohort_id"]].drop_duplicates().sort_values("donor_uid").reset_index(drop=True)
    if donors.donor_uid.duplicated().any():
        raise ValueError("Donor IDs must identify a single source")
    rng = make_numpy_rng("supplement_20261204", "patient_bootstrap", *donors.donor_uid)
    counts = np.ones((1 + N_BOOT, len(donors)))
    for idx in donors.groupby("cohort_id").indices.values():
        n = len(idx)
        counts[1:, idx] = rng.multinomial(n, np.full(n, 1 / n), N_BOOT)
    return dict(zip(donors.donor_uid, donors.index)), counts


def lineage_aurocs(tumor, donor_idx, counts):
    y = tumor.tissue_type.eq("LM").to_numpy()
    if len(np.unique(y)) != 2:
        return np.full(len(counts), np.nan)
    w = compute_lesion_weights(list(tumor.itertuples(index=False)))
    score = tumor.s_bar.to_numpy()
    donor_weights = np.zeros((counts.shape[1], len(tumor)))
    donor_weights[tumor.donor_uid.map(donor_idx), np.arange(len(tumor))] = w
    rank = _prepare_score_rank_matrices(y, score, donor_weights)
    auc = _batch_auroc_from_donor_counts(counts, *rank)
    np.testing.assert_allclose(auc[0], roc_auc_score(y, score, sample_weight=w), atol=1e-12)
    return auc


def summarize(data, dev_index=None):
    rows = []
    for protocol, protocol_data in data.groupby("protocol", sort=True):
        donor_idx, counts = bootstrap_counts(protocol_data)
        for (name, representation), df in protocol_data.groupby(["model_name", "representation"], sort=True):
            lesions = collapse_predictions_to_lesion_level(df)
            tumors = lesions[lesions.tissue_type.isin(["PT", "LM"])]
            normal = lesions[lesions.tissue_type.isin(["NC", "NL", "LV", "CL", "CA"])]
            lineages = ("PanImmune",) if set(df.lineage) == {"PanImmune"} else LINEAGES
            organs = "organ_code" if "organ_code" in normal else "tissue_type"
            patient_organs = normal.groupby(["donor_uid", "lineage", organs], as_index=False).s_bar.mean()
            if dev_index is None:
                n_total, n_eligible = len(df), int(df.is_m2_eligible.sum())
            else:
                held_out = dev_index[dev_index.donor_uid.isin(donor_idx)]
                if lineages == ("PanImmune",):
                    pure_counts = held_out.groupby("library_uid").n_pure_cells.sum()
                    n_total, n_eligible = len(pure_counts), int((pure_counts >= 50).sum())
                else:
                    n_total, n_eligible = len(held_out), int(held_out.is_eligible.sum())
            estimates = np.stack([lineage_aurocs(tumors[tumors.lineage == l], donor_idx, counts) for l in lineages])
            macro = estimates.mean(axis=0)
            valid_boots = macro[1:][np.isfinite(macro[1:])]
            lo, hi = np.quantile(valid_boots, [.025, .975]) if len(valid_boots) else (np.nan, np.nan)
            rows.append(dict(
                protocol=protocol, model_name=name, representation=representation,
                estimand="PanImmune" if lineages == ("PanImmune",) else "three_lineage_macro",
                n_lineages_estimable=int(np.isfinite(estimates[:, 0]).sum()),
                auroc=macro[0], ci_lo=lo, ci_hi=hi, boot_valid=len(valid_boots), boot_requested=N_BOOT,
                **{f"auroc_{l}": v for l, v in zip(lineages, estimates[:, 0])},
                n_bags=n_total, n_eligible=n_eligible, n_prediction_rows=len(df), n_scored=int((~df.is_abstained).sum()),
                n_tumor_donors_unique=tumors.donor_uid.nunique(),
                n_normal_donors_unique=normal.donor_uid.nunique(),
                n_normal_donors_positive_any_lineage_zero=patient_organs.loc[patient_organs.s_bar >= 0, "donor_uid"].nunique(),
            ))
    return pd.DataFrame(rows)


def compare_gates():
    idx = pd.read_parquet(ROOT / "artifacts/m2/lineage_bags_index.parquet")
    libs = idx[idx.cohort_id == "GSE164522"].drop_duplicates("library_uid")
    labels = pd.read_csv(ROOT / "data/raw/dev/GSE164522/GSE164522_CRLM_metadata.csv.gz",
                         usecols=["Unnamed: 0", "celltype_global", "patient", "sample"]).rename(columns={"Unnamed: 0": "barcode"})
    fates = pd.concat([pd.read_parquet(ROOT / r.m2_gate_fates_rel_path, columns=["barcode", "final_fate"])
                       .assign(library_uid=r.library_uid, donor_uid=r.donor_uid) for r in libs.itertuples()])
    df = fates.merge(labels, on="barcode", how="left", validate="one_to_one")
    source_uid = "GSE164522::" + df.patient + "::" + df["sample"].str.replace(" ", "_")
    if df.celltype_global.isna().any() or not df.library_uid.eq(source_uid).all():
        raise ValueError("Missing author annotation or source library mismatch")
    df.groupby(["donor_uid", "library_uid", "celltype_global", "final_fate"]).size().rename("n_cells").to_csv(
        OUT / "author_gate_concordance.csv")


def development():
    dfs = [pd.read_parquet(ROOT / f"artifacts/m4/{tier}/{tier}_outer_predictions.parquet") for tier in ("tier1", "tier2")]
    data = pd.concat(dfs, ignore_index=True)
    if data.duplicated(["protocol", "model_name", "representation", "bag_key"]).any():
        raise ValueError("Duplicate held-out predictions")
    index = pd.read_parquet(ROOT / "artifacts/m2/lineage_bags_index.parquet")
    summarize(data, dev_index=index).to_csv(OUT / "development_patient_benchmarks.csv", index=False)
    compare_gates()


def external():
    base_dir = OUT / "external_baselines"
    old = pd.read_parquet(ROOT / "artifacts/m6/m6_external_predictions.parquet")
    new = pd.read_parquet(base_dir / "predictions.parquet")
    all_scores = pd.concat([new, old.query("protocol=='JointDev' and representation=='PCA-32'")])
    primary = all_scores[all_scores.is_traceable_unique & ~all_scores.is_nonmet_315534_pt &
                         ((all_scores.cohort_id != "E-MTAB-11536") | (all_scores.stimulation_condition == "unstimulated"))]
    e1 = primary[primary.cohort_id.isin(["GSE225857", "GSE315534", "E-MTAB-11536"])]
    tables = []
    lineage_metrics = []
    fits = {(r["model"], r["lineage"]): r for lineage in LINEAGES
            for r in json.loads((base_dir / f"fit_{lineage}.json").read_text())}
    for scope, subset in [("EXT_E1", e1), *primary.groupby("cohort_id")]:
        tables.append(summarize(subset).assign(scope=scope))
        for (name, lin), group in subset[subset.model_name.isin(new.model_name.unique())].groupby(["model_name", "lineage"]):
            fit = fits[name, lin]
            lineage_metrics.append(compute_eight_dim_metrics(
                group, cohort_id=scope, lineage=lin, model_name=name, representation=group.representation.iloc[0],
                train_seconds=fit["fit_seconds"], trainable_params=fit["trainable_params_per_member"],
                n_boot=N_BOOT, stratify_by_source=scope == "EXT_E1", boot_seed_tokens=("supplement_20261204", scope),
            ))
    pd.concat(tables).to_csv(base_dir / "external_patient_benchmarks.csv", index=False)
    pd.DataFrame(lineage_metrics).to_csv(base_dir / "external_lineage_metrics.csv", index=False)
    comparisons = []
    for lin, part in e1.groupby("lineage"):
        for name in new.model_name.unique():
            res = compare_c1_c3_delta_auroc(part[part.model_name == name], part[part.model_name == "PairedBgMIL"],
                comparison_id="post_freeze_baseline", method_a_name=name, method_b_name="PairedBgMIL/PCA",
                cohort_scope="EXT_E1", lineage=lin, seed_tokens=("supplement_20261204", name, lin))
            comparisons.append(res.to_dict())
    pd.DataFrame(comparisons).to_json(base_dir / "common_lesion_comparisons.json", orient="records", indent=2)
    plot_transfer(base_dir)


def plot_transfer(base_dir):
    import matplotlib.pyplot as plt

    methods = ["MeanPool-Linear", "Paired-ABMIL-MatchedBgAblation", "PairedBgMIL", "ElasticNet", "Continuous-scMILD-Adapter"]
    labels = ["MeanPool / PCA", "Matched background ablation / PCA", "PairedBgMIL / PCA",
              "ElasticNet / PCA", "Continuous scMILD adapter"]
    dev = pd.read_csv(OUT / "development_patient_benchmarks.csv").query("protocol == 'JointDev_5Fold'")
    ext = pd.read_csv(base_dir / "external_patient_benchmarks.csv").query("scope == 'EXT_E1'")
    fig, ax = plt.subplots(figsize=(8.6, 3.9), layout="constrained")
    for data, title, color, offset in [(dev, "Development (held-out patients)", "#247d78", -.11),
                                        (ext, "Primary external cohorts", "#ac4d21", .11)]:
        selection = data[data.representation.isin(["PCA-32", "Continuous-Log1pCP10k"])].set_index("model_name").loc[methods]
        for idx, row in enumerate(selection.itertuples()):
            if np.isfinite(row.auroc):
                ax.plot([row.ci_lo, row.ci_hi], [idx + offset] * 2, color=color, lw=2)
                ax.plot(row.auroc, idx + offset, "o", color=color, markersize=6, label=title if idx == 0 else None)
            else:
                ax.text(.51, idx + offset, "Not estimable", color=color, va="center", fontsize=9)
    ax.axvline(.5, color="#9c9c9c", ls=":", lw=1)
    ax.set(yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, 1.02),
           xlabel="Three-lineage macro AUROC (95% patient bootstrap interval)")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#ededed")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(.54, 1.18), ncol=2, frameon=False, fontsize=9)
    fig.savefig(base_dir / "development_external_auroc.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("scope", choices=["development", "external"])
    scope = args.parse_args().scope
    OUT.mkdir(parents=True, exist_ok=True)
    (development if scope == "development" else external)()

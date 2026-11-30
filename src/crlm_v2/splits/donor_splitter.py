"""Clinical-metadata-only donor splitting for CRLM V2 (M1 Step 1).

Anti-leakage contract (V2.7 Master Spec §1.2 item 1 & Part 02 §2.1):
- Builds `artifacts/m1/donor_splits.json` STRICTLY from clinical/sample metadata
  BEFORE reading any expression matrix.
- Constructs the 4-level primary key hierarchy:
    cohort_id -> donor_uid -> tissue_type (PT/LM/NC/NL) -> lesion_uid -> library_uid
- Produces deterministic splits via `make_numpy_rng("donor_splits")`:
    1. JointDev_5Fold (26 donors; >=8 quartet & >=18 tumor-paired donors in every train fold)
    2. Dev245_5Fold (16 donors; explicitly flags Pt18 outer & inner folds; separates Pt18 & Pt16
       so unpaired cohort-level normal shift C_norm remains active when Pt18 is held out)
    3. LOCO_245_to_164
    4. LOCO_164_to_245
"""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import yaml

from crlm_v2.infra.determinism import derive_seed64, make_numpy_rng
from crlm_v2.io.readers import _guarded_open_file


# Authoritative NCBI GEO series matrix clinical mapping for Dev-D1 (GSE245552, 39 libraries, 16 donors)
# Stored as static package data so it is firewall-audited and tracked as a ProvenanceDAG input.
GSE245552_CLINICAL_SAMPLES_PATH = Path(__file__).resolve().with_name(
    "gse245552_clinical_samples.json"
)


def load_gse245552_clinical_samples(
    path: Path | None = None,
    *,
    stage: str = "M1_M2",
) -> tuple[dict[str, str], ...]:
    """Load the static GSE245552 39-library clinical mapping via guarded_open."""
    target = path or GSE245552_CLINICAL_SAMPLES_PATH
    with _guarded_open_file(target, mode="rb", stage=stage) as fh:
        payload = json.loads(fh.read().decode("utf-8"))
    samples = payload["samples"] if isinstance(payload, dict) else payload
    return tuple(dict(row) for row in samples)


def __getattr__(name: str) -> Any:
    if name == "GSE245552_CLINICAL_SAMPLES":
        return load_gse245552_clinical_samples()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

GSE164522_TISSUE_MAP: dict[str, str] = {
    "primary tumor": "PT",
    "metastasis tumor": "LM",
    "primary normal": "NC",
    "metastasis normal": "NL",
}

GSE164522_TISSUE_FILE_MAP: dict[str, str] = {
    "PT": "GSE164522_CRLM_PT_expression.csv.gz",
    "LM": "GSE164522_CRLM_MT_expression.csv.gz",
    "NC": "GSE164522_CRLM_PN_expression.csv.gz",
    "NL": "GSE164522_CRLM_MN_expression.csv.gz",
}

PT18_DONOR_UID = "GSE245552::Pt18"


@dataclass(frozen=True)
class LibraryManifestRecord:
    cohort_id: str
    donor_uid: str
    donor_raw_id: str
    tissue_type: str  # PT | LM | NC | NL
    lesion_uid: str
    library_uid: str
    source_format: str
    value_scale: str
    has_raw_library_features: bool
    raw_sample_label: str
    relative_path: str
    metadata_cell_count: Optional[int] = None


def _slugify_sample(sample: str) -> str:
    return "_".join(sample.strip().split())


def build_dev_clinical_manifest(
    repo_root: str | Path,
    *,
    datasets_yaml_path: str | Path = "configs/datasets_v2.yaml",
    stage: str = "M1_M2",
) -> list[LibraryManifestRecord]:
    """Build the 81-library Dev clinical manifest strictly without reading expression matrices."""
    root = Path(repo_root)
    cfg_path = root / datasets_yaml_path if not Path(datasets_yaml_path).is_absolute() else Path(datasets_yaml_path)
    with _guarded_open_file(cfg_path, mode="rb", stage=stage) as fh:
        datasets_cfg = yaml.safe_load(fh.read().decode("utf-8"))

    cohorts_cfg = datasets_cfg["cohorts"]
    records: list[LibraryManifestRecord] = []

    # 1) GSE245552: verify directory structure ONLY (zero expression file reads)
    cfg_245 = cohorts_cfg["GSE245552"]
    raw_245_rel = str(cfg_245["raw_dir"])
    raw_245_dir = root / raw_245_rel
    if not raw_245_dir.is_dir():
        raise FileNotFoundError(f"Dev cohort GSE245552 directory not found: {raw_245_dir}")

    clinical_245 = load_gse245552_clinical_samples(stage=stage)
    existing_gsms = {p.name for p in raw_245_dir.iterdir() if p.is_dir() and p.name.startswith("GSM")}
    expected_gsms = {row["gsm"] for row in clinical_245}
    if existing_gsms != expected_gsms:
        raise ValueError(
            f"GSE245552 GSM directory mismatch: missing={sorted(expected_gsms - existing_gsms)}, "
            f"unexpected={sorted(existing_gsms - expected_gsms)}"
        )

    for row in clinical_245:
        donor = row["donor"]
        tissue = row["tissue_type"]
        code = row["sample_code"]
        gsm = row["gsm"]
        records.append(
            LibraryManifestRecord(
                cohort_id="GSE245552",
                donor_uid=f"GSE245552::{donor}",
                donor_raw_id=donor,
                tissue_type=tissue,
                lesion_uid=f"GSE245552::{donor}::{tissue}::{code}",
                library_uid=f"GSE245552::{gsm}_{donor}_{code}",
                source_format="10x_mtx",
                value_scale="raw_counts",
                has_raw_library_features=True,
                raw_sample_label=f"{donor}_{code}",
                relative_path=f"{raw_245_rel}/{gsm}",
                metadata_cell_count=None,
            )
        )

    # Verify GSE245552 clinical ceilings against datasets_v2.yaml
    c245 = cfg_245["clinical_ceilings"]
    recs_245 = [r for r in records if r.cohort_id == "GSE245552"]
    assert len(recs_245) == int(cfg_245["n_libraries"]) == 39
    assert len({r.donor_uid for r in recs_245}) == int(c245["n_donors"]) == 16
    assert sum(1 for r in recs_245 if r.tissue_type == "PT") == int(c245["n_pt_libraries"]) == 16
    assert sum(1 for r in recs_245 if r.tissue_type == "LM") == int(c245["n_lm_libraries"]) == 17
    assert sum(1 for r in recs_245 if r.tissue_type == "NC") == int(c245["n_nc_libraries"]) == 4
    assert sum(1 for r in recs_245 if r.tissue_type == "NL") == int(c245["n_nl_libraries"]) == 2

    # 2) GSE164522: read ONLY GSE164522_CRLM_metadata.csv.gz (clinical columns only; NO expression reads!)
    cfg_164 = cohorts_cfg["GSE164522"]
    raw_164_rel = str(cfg_164["raw_dir"])
    meta_164_path = root / raw_164_rel / "GSE164522_CRLM_metadata.csv.gz"
    if not meta_164_path.is_file():
        raise FileNotFoundError(f"GSE164522 clinical metadata not found: {meta_164_path}")

    sample_counts: dict[tuple[str, str, str], int] = {}
    with _guarded_open_file(meta_164_path, mode="rb", stage=stage) as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz:
            text_lines = (line.decode("utf-8") for line in gz)
            reader = csv.DictReader(text_lines)
            for row in reader:
                raw_tissue = row["tissue"].strip()
                if raw_tissue not in GSE164522_TISSUE_MAP:
                    # Exclude PBMC and lymph node strictly per spec
                    continue
                tissue = GSE164522_TISSUE_MAP[raw_tissue]
                patient = row["patient"].strip()
                sample = row["sample"].strip()
                key = (patient, tissue, sample)
                sample_counts[key] = sample_counts.get(key, 0) + 1

    for (patient, tissue, sample), cell_count in sorted(sample_counts.items()):
        slug = _slugify_sample(sample)
        expr_rel = f"{raw_164_rel}/{GSE164522_TISSUE_FILE_MAP[tissue]}"
        records.append(
            LibraryManifestRecord(
                cohort_id="GSE164522",
                donor_uid=f"GSE164522::{patient}",
                donor_raw_id=patient,
                tissue_type=tissue,
                lesion_uid=f"GSE164522::{patient}::{tissue}::{slug}",
                library_uid=f"GSE164522::{patient}::{slug}",
                source_format="pooled_csv",
                value_scale="log1p_cp10k",
                has_raw_library_features=True,
                raw_sample_label=sample,
                relative_path=expr_rel,
                metadata_cell_count=cell_count,
            )
        )

    # Verify GSE164522 clinical ceilings against datasets_v2.yaml
    c164 = cfg_164["clinical_ceilings"]
    recs_164 = [r for r in records if r.cohort_id == "GSE164522"]
    assert len({r.donor_uid for r in recs_164}) == int(c164["n_donors"]) == 10
    assert sum(1 for r in recs_164 if r.tissue_type == "PT") == int(c164["n_pt_samples"]) == 10
    assert sum(1 for r in recs_164 if r.tissue_type == "LM") == int(c164["n_lm_samples"]) == 11
    assert sum(1 for r in recs_164 if r.tissue_type == "NC") == int(c164["n_nc_samples"]) == 10
    assert sum(1 for r in recs_164 if r.tissue_type == "NL") == int(c164["n_nl_samples"]) == 11

    return records


def summarize_donors_from_manifest(
    manifest: Sequence[LibraryManifestRecord],
) -> dict[str, dict[str, Any]]:
    """Aggregate clinical tissue availability per donor from manifest records."""
    by_donor: dict[str, list[LibraryManifestRecord]] = {}
    for rec in manifest:
        by_donor.setdefault(rec.donor_uid, []).append(rec)

    summary: dict[str, dict[str, Any]] = {}
    for donor_uid in sorted(by_donor):
        recs = by_donor[donor_uid]
        counts = {"PT": 0, "LM": 0, "NC": 0, "NL": 0}
        for r in recs:
            counts[r.tissue_type] += 1
        has_pt = counts["PT"] > 0
        has_lm = counts["LM"] > 0
        has_nc = counts["NC"] > 0
        has_nl = counts["NL"] > 0
        summary[donor_uid] = {
            "cohort_id": recs[0].cohort_id,
            "donor_raw_id": recs[0].donor_raw_id,
            "n_libraries": len(recs),
            "n_PT": counts["PT"],
            "n_LM": counts["LM"],
            "n_NC": counts["NC"],
            "n_NL": counts["NL"],
            "has_PT": has_pt,
            "has_LM": has_lm,
            "has_NC": has_nc,
            "has_NL": has_nl,
            "is_tumor_pair": has_pt and has_lm,
            "is_normal_pair": has_nc and has_nl,
            "is_quartet": has_pt and has_lm and has_nc and has_nl,
            "library_uids": sorted(r.library_uid for r in recs),
        }
    return summary


def _donor_stratum(info: Mapping[str, Any]) -> tuple[int, str]:
    """Clinical stratum preserving NL/NC/quartet/tumor-pair balance across folds.

    In GSE245552, placing both `has_NL` donors (`Pt18` and `Pt16`) in the same stratum
    guarantees that outer 5-fold CV puts `Pt18` and `Pt16` into DISTINCT outer folds,
    so the outer fold holding out `Pt18` retains `Pt16` in outer training and keeps the
    unpaired cohort-level normal shift term `C_norm` active (for T_NK & Myeloid). Note
    that in nested CV (`Dev245_5Fold`), the inner folds holding out the remaining NL donor
    while the other NL donor is already in outer test (specifically `outer_0/inner_0` and
    `outer_1/inner_0`) have `n_D_NL = 0` and `C_norm = 0`, exercising zero-safe `SafeMean`.
    """
    cohort = str(info["cohort_id"])
    if info["is_quartet"] and cohort == "GSE164522":
        return (0, f"{cohort}::quartet")
    if info["has_NL"]:
        # Groups Pt18 (quartet) and Pt16 (LM+NL) so they NEVER co-occupy a holdout fold
        return (1, f"{cohort}::has_nl")
    if info["has_NC"] and info["is_tumor_pair"]:
        return (2, f"{cohort}::pair_with_nc")
    if info["has_NC"]:
        return (3, f"{cohort}::unpaired_with_nc")
    if info["is_tumor_pair"]:
        return (4, f"{cohort}::pair_tum_only")
    return (5, f"{cohort}::unpaired_tum_only")


def stratified_donor_kfold(
    donor_uids: Sequence[str],
    donor_summary: Mapping[str, Mapping[str, Any]],
    *,
    n_splits: int = 5,
    rng: np.random.Generator,
) -> list[list[str]]:
    """Deterministic stratified K-fold over donors balancing size, quartets, pairs, and NL/NC."""
    donors = sorted(donor_uids)
    if len(donors) < n_splits:
        raise ValueError(f"Cannot build {n_splits}-fold split with only {len(donors)} donors")

    strata: dict[tuple[int, str], list[str]] = {}
    for d in donors:
        strata.setdefault(_donor_stratum(donor_summary[d]), []).append(d)

    folds: list[list[str]] = [[] for _ in range(n_splits)]
    fold_quartets = [0] * n_splits
    fold_pairs = [0] * n_splits
    fold_nl = [0] * n_splits
    fold_nc = [0] * n_splits

    for skey in sorted(strata.keys()):
        members = list(strata[skey])
        perm = rng.permutation(len(members))
        shuffled = [members[int(i)] for i in perm]

        # Track per-stratum count per fold so items within the same stratum spread evenly
        stratum_count = [0] * n_splits
        for d in shuffled:
            info = donor_summary[d]
            # Pick fold minimizing:
            # 1) count from this stratum (guarantees Pt18 and Pt16 get distinct folds!)
            # 2) if quartet: fold_quartets; if has_NL: fold_nl; if has_NC: fold_nc
            # 3) total fold size
            # 4) tumor-pair count
            # 5) deterministic fold index
            best_fold = min(
                range(n_splits),
                key=lambda f: (
                    stratum_count[f],
                    fold_quartets[f] if info["is_quartet"] else 0,
                    fold_nl[f] if info["has_NL"] else 0,
                    fold_nc[f] if info["has_NC"] else 0,
                    len(folds[f]),
                    fold_pairs[f] if info["is_tumor_pair"] else 0,
                    f,
                ),
            )
            folds[best_fold].append(d)
            stratum_count[best_fold] += 1
            if info["is_quartet"]:
                fold_quartets[best_fold] += 1
            if info["is_tumor_pair"]:
                fold_pairs[best_fold] += 1
            if info["has_NL"]:
                fold_nl[best_fold] += 1
            if info["has_NC"]:
                fold_nc[best_fold] += 1

    return [sorted(f) for f in folds]


def _sampling_level_seven_sets(
    donor_uids: Sequence[str],
    donor_summary: Mapping[str, Mapping[str, Any]],
) -> dict[str, int]:
    d_pt = [d for d in donor_uids if donor_summary[d]["has_PT"]]
    d_lm = [d for d in donor_uids if donor_summary[d]["has_LM"]]
    d_tum = [d for d in donor_uids if donor_summary[d]["has_PT"] or donor_summary[d]["has_LM"]]
    p_tum = [d for d in donor_uids if donor_summary[d]["is_tumor_pair"]]
    d_nc = [d for d in donor_uids if donor_summary[d]["has_NC"]]
    d_nl = [d for d in donor_uids if donor_summary[d]["has_NL"]]
    p_norm = [d for d in donor_uids if donor_summary[d]["is_normal_pair"]]
    q_set = [d for d in donor_uids if donor_summary[d]["is_quartet"]]
    cohorts_nc = {donor_summary[d]["cohort_id"] for d in d_nc}
    cohorts_nl = {donor_summary[d]["cohort_id"] for d in d_nl}
    c_norm = sorted(cohorts_nc & cohorts_nl)
    return {
        "n_donors": len(donor_uids),
        "n_D_PT": len(d_pt),
        "n_D_LM": len(d_lm),
        "n_D_tum": len(d_tum),
        "n_P_tum": len(p_tum),
        "n_P_norm": len(p_norm),
        "n_C_norm": len(c_norm),
        "n_D_NC": len(d_nc),
        "n_D_NL": len(d_nl),
        "n_Q": len(q_set),
    }


def _build_inner_folds_payload(
    train_donors: Sequence[str],
    donor_summary: Mapping[str, Mapping[str, Any]],
    *,
    n_inner: int,
    rng: np.random.Generator,
    track_pt18: bool = False,
) -> tuple[list[dict[str, Any]], Optional[int]]:
    val_folds = stratified_donor_kfold(train_donors, donor_summary, n_splits=n_inner, rng=rng)
    train_set = set(train_donors)
    inner_entries: list[dict[str, Any]] = []
    pt18_inner_val_fold: Optional[int] = None

    for k, val_d in enumerate(val_folds):
        val_set = set(val_d)
        tr_d = sorted(train_set - val_set)
        assert not (set(tr_d) & val_set), "Inner fold donor overlap!"
        tr_stats = _sampling_level_seven_sets(tr_d, donor_summary)
        val_stats = _sampling_level_seven_sets(val_d, donor_summary)
        assert tr_stats["n_D_PT"] >= 1 and tr_stats["n_D_LM"] >= 1, (
            f"Inner fold {k} training set lacks dual tumor classes: {tr_stats}"
        )
        entry: dict[str, Any] = {
            "inner_fold": k,
            "train_donors": tr_d,
            "val_donors": val_d,
            "sampling_counts_train": tr_stats,
            "sampling_counts_val": val_stats,
        }
        if track_pt18:
            in_val = PT18_DONOR_UID in val_set
            in_tr = PT18_DONOR_UID in set(tr_d)
            if in_val:
                pt18_inner_val_fold = k
            entry["pt18_in_inner_train"] = in_tr
            entry["pt18_in_inner_val"] = in_val
        inner_entries.append(entry)
    return inner_entries, pt18_inner_val_fold


def build_donor_splits(
    manifest: Sequence[LibraryManifestRecord],
    *,
    master_seed: int = 20260201,
    n_outer: int = 5,
    n_inner: int = 5,
) -> dict[str, Any]:
    """Generate JointDev_5Fold, Dev245_5Fold, LOCO_245_to_164, and LOCO_164_to_245 splits."""
    donor_summary = summarize_donors_from_manifest(manifest)
    all_donors = sorted(donor_summary.keys())
    donors_245 = sorted(d for d, info in donor_summary.items() if info["cohort_id"] == "GSE245552")
    donors_164 = sorted(d for d, info in donor_summary.items() if info["cohort_id"] == "GSE164522")

    rng = make_numpy_rng("donor_splits", master_seed=master_seed)
    seed64 = int(derive_seed64("donor_splits", master_seed=master_seed))

    # 1) JointDev_5Fold (26 donors)
    joint_test_folds = stratified_donor_kfold(all_donors, donor_summary, n_splits=n_outer, rng=rng)
    joint_outer_entries: list[dict[str, Any]] = []
    joint_pt18_outer_fold: Optional[int] = None
    joint_pt18_inner_map: dict[str, Optional[int]] = {}
    all_set = set(all_donors)
    for f, test_d in enumerate(joint_test_folds):
        test_set = set(test_d)
        train_d = sorted(all_set - test_set)
        assert not (set(train_d) & test_set)
        tr_stats = _sampling_level_seven_sets(train_d, donor_summary)
        te_stats = _sampling_level_seven_sets(test_d, donor_summary)
        # Hard V2.7 spec constraints on JointDev_5Fold sampling layer
        assert tr_stats["n_Q"] >= 8, f"JointDev_5Fold outer fold {f} has <8 training quartets: {tr_stats}"
        assert tr_stats["n_P_tum"] >= 18, f"JointDev_5Fold outer fold {f} has <18 training tumor pairs: {tr_stats}"

        inner_entries, pt18_inner_k = _build_inner_folds_payload(
            train_d, donor_summary, n_inner=n_inner, rng=rng, track_pt18=True
        )
        pt18_role = "outer_test" if PT18_DONOR_UID in test_set else "outer_train"
        if pt18_role == "outer_test":
            joint_pt18_outer_fold = f
        joint_pt18_inner_map[str(f)] = pt18_inner_k
        joint_outer_entries.append(
            {
                "outer_fold": f,
                "train_donors": train_d,
                "test_donors": test_d,
                "sampling_counts_train": tr_stats,
                "sampling_counts_test": te_stats,
                "pt18_role": pt18_role,
                "pt18_inner_val_fold": pt18_inner_k,
                "inner_folds": inner_entries,
            }
        )

    # 2) Dev245_5Fold (16 donors, explicitly tracking Pt18 outer & inner folds)
    dev245_test_folds = stratified_donor_kfold(donors_245, donor_summary, n_splits=n_outer, rng=rng)
    dev245_outer_entries: list[dict[str, Any]] = []
    dev245_pt18_outer_fold: Optional[int] = None
    dev245_pt18_inner_map: dict[str, Optional[int]] = {}
    set_245 = set(donors_245)
    for f, test_d in enumerate(dev245_test_folds):
        test_set = set(test_d)
        train_d = sorted(set_245 - test_set)
        assert not (set(train_d) & test_set)
        tr_stats = _sampling_level_seven_sets(train_d, donor_summary)
        te_stats = _sampling_level_seven_sets(test_d, donor_summary)
        inner_entries, pt18_inner_k = _build_inner_folds_payload(
            train_d, donor_summary, n_inner=n_inner, rng=rng, track_pt18=True
        )
        pt18_role = "outer_test" if PT18_DONOR_UID in test_set else "outer_train"
        if pt18_role == "outer_test":
            dev245_pt18_outer_fold = f
            # Verify Test 7 invariant: when Pt18 is held out, C_norm MUST remain active (Pt16 in train + >=1 NC in train)
            assert tr_stats["n_Q"] == 0 and tr_stats["n_P_norm"] == 0
            assert tr_stats["n_C_norm"] >= 1, (
                f"Dev245_5Fold outer fold {f} holding out Pt18 lost unpaired C_norm: {tr_stats}"
            )
        dev245_pt18_inner_map[str(f)] = pt18_inner_k
        dev245_outer_entries.append(
            {
                "outer_fold": f,
                "train_donors": train_d,
                "test_donors": test_d,
                "sampling_counts_train": tr_stats,
                "sampling_counts_test": te_stats,
                "pt18_role": pt18_role,
                "pt18_inner_val_fold": pt18_inner_k,
                "inner_folds": inner_entries,
            }
        )
    assert dev245_pt18_outer_fold is not None

    # 3) LOCO_245_to_164
    loco_245_inner, loco_245_pt18_inner = _build_inner_folds_payload(
        donors_245, donor_summary, n_inner=n_inner, rng=rng, track_pt18=True
    )
    loco_245_to_164 = {
        "train_cohorts": ["GSE245552"],
        "test_cohorts": ["GSE164522"],
        "train_donors": donors_245,
        "test_donors": donors_164,
        "sampling_counts_train": _sampling_level_seven_sets(donors_245, donor_summary),
        "sampling_counts_test": _sampling_level_seven_sets(donors_164, donor_summary),
        "pt18_donor_uid": PT18_DONOR_UID,
        "pt18_inner_val_fold": loco_245_pt18_inner,
        "inner_folds": loco_245_inner,
    }

    # 4) LOCO_164_to_245
    loco_164_inner, _ = _build_inner_folds_payload(
        donors_164, donor_summary, n_inner=n_inner, rng=rng, track_pt18=False
    )
    loco_164_to_245 = {
        "train_cohorts": ["GSE164522"],
        "test_cohorts": ["GSE245552"],
        "train_donors": donors_164,
        "test_donors": donors_245,
        "sampling_counts_train": _sampling_level_seven_sets(donors_164, donor_summary),
        "sampling_counts_test": _sampling_level_seven_sets(donors_245, donor_summary),
        "inner_folds": loco_164_inner,
    }

    return {
        "schema_version": "2.7.0",
        "built_from_expression_matrices": False,
        "rng_provenance": {
            "adapter": "make_numpy_rng",
            "token_prefix": "donor_splits",
            "master_seed": master_seed,
            "seed64": seed64,
        },
        "cohorts": ["GSE245552", "GSE164522"],
        "n_donors_total": len(all_donors),
        "n_libraries_total": len(manifest),
        "sampling_counts_all_dev": _sampling_level_seven_sets(all_donors, donor_summary),
        "donor_summary": donor_summary,
        "library_manifest": [asdict(rec) for rec in manifest],
        "protocols": {
            "JointDev_5Fold": {
                "n_splits": n_outer,
                "n_inner_splits": n_inner,
                "donors": all_donors,
                "pt18_donor_uid": PT18_DONOR_UID,
                "pt18_outer_fold": joint_pt18_outer_fold,
                "pt18_inner_fold_by_outer_fold": joint_pt18_inner_map,
                "outer_folds": joint_outer_entries,
            },
            "Dev245_5Fold": {
                "n_splits": n_outer,
                "n_inner_splits": n_inner,
                "donors": donors_245,
                "pt18_donor_uid": PT18_DONOR_UID,
                "pt18_outer_fold": dev245_pt18_outer_fold,
                "pt18_inner_fold_by_outer_fold": dev245_pt18_inner_map,
                "outer_folds": dev245_outer_entries,
            },
            "LOCO_245_to_164": loco_245_to_164,
            "LOCO_164_to_245": loco_164_to_245,
        },
    }


def generate_and_save_donor_splits(
    repo_root: str | Path,
    output_path: str | Path = "artifacts/m1/donor_splits.json",
    *,
    datasets_yaml_path: str | Path = "configs/datasets_v2.yaml",
    master_seed: int = 20260201,
    stage: str = "M1_M2",
) -> dict[str, Any]:
    """Build clinical-only Dev splits and write artifacts/m1/donor_splits.json."""
    root = Path(repo_root)
    manifest = build_dev_clinical_manifest(
        root, datasets_yaml_path=datasets_yaml_path, stage=stage
    )
    payload = build_donor_splits(manifest, master_seed=master_seed)
    out = root / output_path if not Path(output_path).is_absolute() else Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

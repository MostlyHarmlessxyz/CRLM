"""CRLM V2 clinical-only donor stratification and split generation."""

from typing import Any

from crlm_v2.splits.donor_splitter import (
    GSE245552_CLINICAL_SAMPLES_PATH,
    LibraryManifestRecord,
    build_dev_clinical_manifest,
    build_donor_splits,
    generate_and_save_donor_splits,
    load_gse245552_clinical_samples,
    stratified_donor_kfold,
)


def __getattr__(name: str) -> Any:
    if name == "GSE245552_CLINICAL_SAMPLES":
        return load_gse245552_clinical_samples()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GSE245552_CLINICAL_SAMPLES",
    "GSE245552_CLINICAL_SAMPLES_PATH",
    "LibraryManifestRecord",
    "build_dev_clinical_manifest",
    "build_donor_splits",
    "generate_and_save_donor_splits",
    "load_gse245552_clinical_samples",
    "stratified_donor_kfold",
]

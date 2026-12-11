"""Unified frozen inference CLI (`crlm-v2 predict`) natively supporting all 4 physical scRNA-seq formats.

Implements V2.7 Master Specification §1.3 item 6 & Part 04 §1:
- Natively ingests all 4 physical formats via `crlm_v2.io.readers` + `guarded_open`:
  1. `10x_mtx` (10x Genomics MTX directory)
  2. `10x_h5` (CellRanger v2/v3 or Xenium `.h5`)
  3. `pooled_csv` (pooled `CSV.gz` / `TXT.gz` + cell metadata)
  4. `h5ad` (backed read-only `.h5ad`)
- Applies HGNC canonical symbol alignment, single-library independent measurement mask `m_g(b)`,
  symmetric single-library QC, and frozen 4-step 3-valued M2 major-lineage gating.
- Loads frozen serialized `PredictorT` bundles safely (`weights_only=True`, zero pickle execution)
  and runs strict `model.eval()` + `torch.inference_mode()` + FP32 + `allow_tf32=False` inference.
- Outputs state score `s_bar`, calibrated probability `p_T`, zero-point (`0.0`) & frozen 75%-sens
  calls, additive cell contributions `phi_{b,c}`, actual-operator gene attributions `A_{k,O}^T W_proj^T beta`,
  abstention reasons, uncertainty flags, and Task B paired donor readouts when PT & LM are both present.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from crlm_v2.encoders.fold_pca import BagExpressionInput, FoldPCAEncoder, normalize_bag_on_gene_axis
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import configure_deterministic_fp32, enforce_eval_inference_mode
from crlm_v2.infra.firewall import guarded_open, validate_path_access
from crlm_v2.infra.provenance import sha256_file
from crlm_v2.io.hgnc_aligner import HGNCAligner, align_library_to_hgnc
from crlm_v2.io.library_mask import MASK_MODE_CONSERVATIVE_NONZERO, compute_library_mask
from crlm_v2.io.readers import (
    RawLibraryData,
    _verify_and_cast_raw_counts,
    read_10x_h5_library,
    read_10x_mtx_library,
    read_pooled_delimited_libraries,
)
from crlm_v2.models.fit_operator import (
    BagPredictionResult,
    HyperparamGamma,
    InnerFoldMember,
    MODEL_STATUS_OK,
    PlattCalibrator,
    PredictorT,
)
from crlm_v2.models.paired_bg_mil import build_mil_model
from crlm_v2.qc.library_qc import LibraryQCConfig, run_library_qc
from crlm_v2.qc.lineage_gate_m2 import (
    CANONICAL_LINEAGES,
    load_frozen_lineage_gate_config,
    load_gate_axis_genes,
    run_m2_lineage_gate,
)


BUNDLE_MANIFEST_NAME = "bundle_manifest.json"


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 1. Safe Pickle-Free Frozen Predictor Bundle Serialization
# ---------------------------------------------------------------------------

def save_predictor_bundle(
    predictor: PredictorT,
    bundle_dir: Path,
    *,
    lineage: str,
    stage: str = "M4_TIER2",
    repo_root: Optional[Path] = None,
    scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
    scgpt_ckpt_sha256: Optional[str] = None,
    scgpt_vocab_sha256: Optional[str] = None,
    scgpt_args_sha256: Optional[str] = None,
    scgpt_representation_spec_sha256: Optional[str] = None,
) -> Path:
    """Persist a frozen `PredictorT` ensemble safely (`state_dict` + `.npz` + JSON manifest, zero pickle)."""
    if not predictor.is_evaluable or predictor.platt is None or predictor.gamma_star is None:
        raise ValueError(f"Cannot save non-evaluable PredictorT (status={predictor.status!r})")

    out_dir = Path(bundle_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    member_specs: List[Dict[str, Any]] = []

    if scgpt_encoder is not None:
        scgpt_ckpt_sha256 = scgpt_ckpt_sha256 or str(scgpt_encoder.ckpt_sha256)
        scgpt_vocab_sha256 = scgpt_vocab_sha256 or str(scgpt_encoder.vocab_sha256)
        scgpt_args_sha256 = scgpt_args_sha256 or str(scgpt_encoder.args_sha256)
        scgpt_representation_spec_sha256 = (
            scgpt_representation_spec_sha256 or str(scgpt_encoder.representation_spec_sha256())
        )

    if predictor.representation.startswith("scGPT"):
        missing_pins = [
            k
            for k, v in (
                ("scgpt_ckpt_sha256", scgpt_ckpt_sha256),
                ("scgpt_vocab_sha256", scgpt_vocab_sha256),
                ("scgpt_args_sha256", scgpt_args_sha256),
                ("scgpt_representation_spec_sha256", scgpt_representation_spec_sha256),
            )
            if not isinstance(v, str) or len(v) != 64
        ]
        if missing_pins:
            raise ValueError(
                f"Cannot save unpinned scGPT predictor bundle: missing/invalid 64-char SHA-256 pins {missing_pins}. "
                "Pass `scgpt_encoder=...` or all 4 SHA-256 digests explicitly."
            )

    for mem in predictor.members:
        weights_name = f"member_{mem.fold_idx}_weights.pt"
        weights_path = out_dir / weights_name
        resolved_w = validate_path_access(weights_path, stage=stage, mode="wb", repo_root=repo_root)
        # Save CPU FP32 pure tensor state_dict
        sd_cpu = {k: v.detach().cpu().to(dtype=torch.float32) for k, v in mem.model.state_dict().items()}
        torch.save(sd_cpu, resolved_w)

        pca_name: Optional[str] = None
        if mem.pca_encoder is not None:
            pca_name = f"member_{mem.fold_idx}_pca.npz"
            mem.pca_encoder.save_npz(out_dir / pca_name, stage=stage, repo_root=repo_root)

        proj_dim = int(getattr(mem.model, "proj_dim", 32))
        attn_dim = int(getattr(mem.model, "attn_dim", getattr(mem.model, "hidden_dim", 32)))
        drop_mod = getattr(mem.model, "attn_dropout", getattr(mem.model, "dropout", None))
        dropout_p = float(getattr(drop_mod, "p", 0.2)) if drop_mod is not None else 0.2

        member_specs.append(
            {
                "fold_idx": int(mem.fold_idx),
                "in_dim": int(mem.model.in_dim),
                "proj_dim": proj_dim,
                "attn_dim": attn_dim,
                "dropout": dropout_p,
                "train_axis_genes": list(mem.train_axis_genes),
                "train_axis_sha256": str(mem.train_axis_sha256),
                "train_donors": list(mem.train_donors),
                "weights_file": weights_name,
                "pca_file": pca_name,
                "member_state_sha256": mem.state_sha256(),
            }
        )

    manifest = {
        "schema_version": "2.7.0",
        "saved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": predictor.status,
        "model_name": predictor.model_name,
        "representation": predictor.representation,
        "lineage": str(lineage),
        "gamma_star": predictor.gamma_star.to_dict(),
        "platt": predictor.platt.to_dict(),
        "tau_raw_0": float(predictor.tau_raw_0),
        "tau_raw_sens75": float(predictor.tau_raw_sens75),
        "oof_achieved_sens75": float(predictor.oof_achieved_sens75),
        "sens50_feasibility_fallback": bool(predictor.sens50_feasibility_fallback),
        "trainable_params_per_member": int(predictor.trainable_params_per_member),
        "predictor_sha256": predictor.predictor_sha256(),
        "scgpt_ckpt_sha256": scgpt_ckpt_sha256,
        "scgpt_vocab_sha256": scgpt_vocab_sha256,
        "scgpt_args_sha256": scgpt_args_sha256,
        "scgpt_representation_spec_sha256": scgpt_representation_spec_sha256,
        "oof_predictions": list(predictor.oof_predictions),
        "members": member_specs,
    }
    manifest_path = out_dir / BUNDLE_MANIFEST_NAME
    with guarded_open(manifest_path, "w", stage=stage, repo_root=repo_root, encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return manifest_path


def load_predictor_bundle(
    bundle_dir: Path,
    *,
    stage: str = "M4_TIER2",
    repo_root: Optional[Path] = None,
) -> Tuple[PredictorT, Dict[str, Any]]:
    """Load a frozen `PredictorT` bundle safely (`weights_only=True`) and verify its SHA-256 digest."""
    configure_deterministic_fp32()
    bdir = Path(bundle_dir).resolve()
    manifest_path = bdir / BUNDLE_MANIFEST_NAME
    with guarded_open(manifest_path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        manifest = json.loads(fh.read().decode("utf-8"))

    g_dict = manifest["gamma_star"]
    gamma_star = HyperparamGamma(
        lambda_pair=float(g_dict["lambda_pair"]),
        lambda_shift=float(g_dict["lambda_shift"]),
        lambda_hinge=float(g_dict["lambda_hinge"]),
        lambda_excess=float(g_dict["lambda_excess"]),
        lambda_l2=float(g_dict["lambda_l2"]),
    )
    p_dict = manifest["platt"]
    platt = PlattCalibrator(
        a=float(p_dict["a"]),
        c=float(p_dict["c"]),
        used_degenerate_sd_fallback=bool(p_dict["used_degenerate_sd_fallback"]),
        oof_score_sd=float(p_dict["oof_score_sd"]),
        weighted_pos_rate=float(p_dict["weighted_pos_rate"]),
    )

    members: List[InnerFoldMember] = []
    for ms in manifest["members"]:
        model = build_mil_model(
            str(manifest["model_name"]),
            in_dim=int(ms["in_dim"]),
            proj_dim=int(ms["proj_dim"]),
            attn_dim=int(ms["attn_dim"]),
            dropout=float(ms["dropout"]),
            seed_tokens=("load_placeholder", ms["fold_idx"]),
            device="cpu",
        )
        w_path = validate_path_access(
            bdir / str(ms["weights_file"]), stage=stage, mode="rb", repo_root=repo_root, compute_sha256=True
        )
        state_dict = torch.load(w_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        enforce_eval_inference_mode(model, freeze_params=True)

        pca_enc: Optional[FoldPCAEncoder] = None
        if ms.get("pca_file"):
            pca_enc = FoldPCAEncoder.load_npz(
                bdir / str(ms["pca_file"]), stage=stage, repo_root=repo_root
            )

        mem = InnerFoldMember(
            fold_idx=int(ms["fold_idx"]),
            model_name=str(manifest["model_name"]),
            representation=str(manifest["representation"]),
            gamma=gamma_star,
            train_axis_genes=tuple(str(g) for g in ms["train_axis_genes"]),
            train_axis_sha256=str(ms["train_axis_sha256"]),
            pca_encoder=pca_enc,
            model=model,
            final_train_diag={},
            train_seconds=0.0,
            train_donors=tuple(str(d) for d in ms.get("train_donors", [])),
        )
        expected_mem_sha = ms.get("member_state_sha256")
        if expected_mem_sha and mem.state_sha256() != expected_mem_sha:
            raise ValueError(
                f"Member {mem.fold_idx} state SHA-256 drift in {bdir}: "
                f"expected={expected_mem_sha}, actual={mem.state_sha256()}"
            )
        members.append(mem)

    predictor = PredictorT(
        status=str(manifest.get("status", MODEL_STATUS_OK)),
        model_name=str(manifest["model_name"]),
        representation=str(manifest["representation"]),
        members=members,
        gamma_star=gamma_star,
        platt=platt,
        tau_raw_0=float(manifest["tau_raw_0"]),
        tau_raw_sens75=float(manifest["tau_raw_sens75"]),
        oof_achieved_sens75=float(manifest["oof_achieved_sens75"]),
        sens50_feasibility_fallback=bool(manifest.get("sens50_feasibility_fallback", False)),
        oof_predictions=list(manifest.get("oof_predictions", [])),
        trainable_params_per_member=int(manifest.get("trainable_params_per_member", 0)),
    )
    expected_sha = manifest.get("predictor_sha256")
    if expected_sha and predictor.predictor_sha256() != expected_sha:
        raise ValueError(
            f"Predictor bundle SHA-256 mismatch in {bdir}: "
            f"expected={expected_sha}, actual={predictor.predictor_sha256()}"
        )
    if predictor.representation.startswith("scGPT"):
        missing_pins = [
            k
            for k in (
                "scgpt_ckpt_sha256",
                "scgpt_vocab_sha256",
                "scgpt_args_sha256",
                "scgpt_representation_spec_sha256",
            )
            if not isinstance(manifest.get(k), str) or len(str(manifest.get(k))) != 64
        ]
        if missing_pins:
            raise ValueError(
                f"Unpinned scGPT predictor bundle rejected in {bdir}: missing mandatory SHA-256 pins {missing_pins}."
            )
    return predictor, manifest


# ---------------------------------------------------------------------------
# 2. Format Detection & Unified 4-Format Ingestion
# ---------------------------------------------------------------------------

def infer_input_format(input_path: Path) -> str:
    """Auto-detect physical scRNA-seq input format among the 4 canonical formats."""
    if input_path.is_dir():
        return "10x_mtx"
    name = input_path.name.lower()
    if name.endswith(".h5ad"):
        return "h5ad"
    if name.endswith((".h5", ".hdf5")):
        return "10x_h5"
    if any(ext in name for ext in (".csv", ".tsv", ".txt")):
        return "pooled_csv"
    raise ValueError(
        f"Cannot auto-detect format for {input_path}; pass --format explicitly "
        "(10x_mtx | 10x_h5 | pooled_csv | h5ad)."
    )


def iter_raw_libraries_for_predict(
    *,
    input_path: Path,
    fmt: str,
    stage: str,
    repo_root: Path,
    metadata_path: Optional[Path] = None,
    cohort_id: str = "NEW_COHORT",
    donor_uid: Optional[str] = None,
    tissue_type: str = "UNKNOWN",
    lesion_uid: Optional[str] = None,
    library_uid: Optional[str] = None,
    value_scale: Optional[str] = None,
    has_raw_library_features: Optional[bool] = None,
    barcode_col: str = "barcode",
    cohort_col: str = "cohort_id",
    donor_col: str = "donor_uid",
    tissue_col: str = "tissue_type",
    lesion_col: str = "lesion_uid",
    library_col: str = "library_uid",
    orientation: str = "genes_by_cells",
    matrix_source: str = "X",
    gene_id_col: Optional[str] = None,
    gene_symbol_col: Optional[str] = None,
) -> Iterator[RawLibraryData]:
    """Stream physical capture libraries lazily from any of the 4 supported formats (constant memory for H5AD)."""
    resolved_fmt = infer_input_format(input_path) if fmt == "auto" else fmt
    stem_id = input_path.name.split(".")[0]
    eff_donor = donor_uid or f"{cohort_id}::{stem_id}"
    eff_lib = library_uid or f"{eff_donor}::{tissue_type}"
    eff_lesion = lesion_uid or f"{eff_donor}::{tissue_type}::L1"

    if resolved_fmt == "10x_mtx":
        raw_feat = True if has_raw_library_features is None else bool(has_raw_library_features)
        yield read_10x_mtx_library(
            input_path,
            cohort_id=cohort_id,
            donor_uid=eff_donor,
            tissue_type=tissue_type,
            lesion_uid=eff_lesion,
            library_uid=eff_lib,
            has_raw_library_features=raw_feat,
            stage=stage,
        )
        return

    if resolved_fmt == "10x_h5":
        raw_feat = True if has_raw_library_features is None else bool(has_raw_library_features)
        yield read_10x_h5_library(
            input_path,
            cohort_id=cohort_id,
            donor_uid=eff_donor,
            tissue_type=tissue_type,
            lesion_uid=eff_lesion,
            library_uid=eff_lib,
            has_raw_library_features=raw_feat,
            stage=stage,
        )
        return

    if resolved_fmt == "pooled_csv":
        if metadata_path is None:
            raise ValueError("--metadata is required for --format pooled_csv.")
        meta_resolved = validate_path_access(metadata_path, stage=stage, mode="rb", repo_root=repo_root)
        sep_meta = "\t" if any(x in meta_resolved.name.lower() for x in (".tsv", ".txt")) else ","
        meta_df = pd.read_csv(meta_resolved, sep=sep_meta)
        # Fill default cohort/lesion columns if omitted in minimal metadata tables
        if cohort_col not in meta_df.columns:
            meta_df[cohort_col] = cohort_id
        if lesion_col not in meta_df.columns:
            meta_df[lesion_col] = meta_df[library_col].astype(str)
        raw_feat = False if has_raw_library_features is None else bool(has_raw_library_features)
        v_scale = value_scale or "log1p_cp10k"
        libs_map = read_pooled_delimited_libraries(
            input_path,
            meta_df,
            barcode_col=barcode_col,
            cohort_col=cohort_col,
            donor_col=donor_col,
            tissue_col=tissue_col,
            lesion_col=lesion_col,
            library_col=library_col,
            value_scale=v_scale,
            has_raw_library_features=raw_feat,
            orientation=orientation,
            stage=stage,
        )
        for k in sorted(libs_map.keys()):
            yield libs_map[k]
        return

    if resolved_fmt == "h5ad":
        # CONSERVATIVE DEFAULT (Master Spec §1.1.2): shared .var header in multi-library .h5ad may be
        # union-padded with zeros, so default to has_raw_library_features=False (UNKNOWN_ZERO_MASKED_OUT)
        # unless explicitly proven via --has-raw-library-features! Stream libraries lazily via h5py + sparse_dataset.
        raw_feat = False if has_raw_library_features is None else bool(has_raw_library_features)
        v_scale = value_scale or "raw_counts"
        yield from _stream_h5ad_libraries_h5py(
            input_path,
            cohort_id=cohort_id,
            donor_col=donor_col,
            tissue_col=tissue_col,
            library_col=library_col,
            lesion_col=lesion_col,
            matrix_source=matrix_source,
            gene_id_col=gene_id_col,
            gene_symbol_col=gene_symbol_col,
            value_scale=v_scale,
            has_raw_library_features=raw_feat,
            stage=stage,
            repo_root=repo_root,
        )
        return

    raise ValueError(f"Unsupported --format={resolved_fmt!r}; expected auto|10x_mtx|10x_h5|pooled_csv|h5ad.")


def _stream_h5ad_libraries_h5py(
    h5ad_path: Path,
    *,
    cohort_id: str,
    donor_col: str,
    tissue_col: str,
    library_col: str,
    lesion_col: Optional[str] = None,
    matrix_source: str = "X",
    gene_id_col: Optional[str] = None,
    gene_symbol_col: Optional[str] = None,
    value_scale: str = "raw_counts",
    has_raw_library_features: bool = False,
    stage: str = "M4_TIER2",
    repo_root: Optional[Path] = None,
) -> Iterator[RawLibraryData]:
    """Stream one library at a time directly via `h5py` + `anndata.io.sparse_dataset`.

    Avoids `ad.read_h5ad(..., backed='r')`, which eagerly loads ALL `layers/*` into RAM on open!
    Only `/obs`, `/var` (or `/raw/var`), and the requested library row slice of the single selected
    matrix (`X`, `raw/X`, or `layers/<name>`) are ever touched or materialized.
    """
    from anndata import io as ad_io

    path = Path(h5ad_path)
    if not path.is_file():
        raise FileNotFoundError(f"H5AD file does not exist: {path}")
    resolved_p = validate_path_access(
        path, stage=stage, mode="rb", repo_root=repo_root, compute_sha256=True
    )

    with h5py.File(resolved_p, "r") as f:
        obs = ad_io.read_elem(f["obs"]).copy()
        keep_positions = np.arange(len(obs), dtype=np.int64)
        obs_sub = obs.copy()
        obs_sub["_orig_barcode"] = obs.index.astype(str).to_numpy()
        obs_sub["_orig_pos"] = keep_positions

        if matrix_source == "raw":
            if "raw" not in f or "X" not in f["raw"]:
                raise ValueError(f"matrix_source='raw' requested but /raw/X is missing in {resolved_p}")
            var_df = ad_io.read_elem(f["raw"]["var"])
            mat_node = f["raw"]["X"]
        elif matrix_source.startswith("layer:"):
            layer_name = matrix_source.split(":", 1)[1]
            if "layers" not in f or layer_name not in f["layers"]:
                avail = sorted(f["layers"].keys()) if "layers" in f else []
                raise KeyError(f"Layer {layer_name!r} not found in {resolved_p}; available={avail}")
            var_df = ad_io.read_elem(f["var"])
            mat_node = f["layers"][layer_name]
        elif matrix_source == "X":
            var_df = ad_io.read_elem(f["var"])
            mat_node = f["X"]
        else:
            raise ValueError(f"Unsupported matrix_source: {matrix_source!r}")

        source_mat = ad_io.sparse_dataset(mat_node) if isinstance(mat_node, h5py.Group) else mat_node

        if gene_id_col and gene_id_col in var_df.columns:
            gene_ids = var_df[gene_id_col].astype(str).to_numpy(dtype=object)
        else:
            gene_ids = var_df.index.astype(str).to_numpy(dtype=object)

        if gene_symbol_col and gene_symbol_col in var_df.columns:
            gene_symbols = var_df[gene_symbol_col].astype(str).to_numpy(dtype=object)
        else:
            gene_symbols = var_df.index.astype(str).to_numpy(dtype=object)

        l_col = lesion_col or library_col
        for lib_key, grp in obs_sub.groupby(library_col, sort=True, observed=True):
            row_idx = np.sort(grp["_orig_pos"].to_numpy(dtype=np.int64))
            grp_ordered = grp.set_index("_orig_pos").loc[row_idx]
            first = grp_ordered.iloc[0]

            tissue_type = str(first[tissue_col])
            donor_raw = str(first[donor_col])
            donor_uid = donor_raw if "::" in donor_raw else f"{cohort_id}::{donor_raw}"
            lib_raw = str(lib_key)
            library_uid = lib_raw if "::" in lib_raw else f"{cohort_id}::{lib_raw}"
            lesion_raw = str(first[l_col])
            lesion_uid = lesion_raw if "::" in lesion_raw else f"{cohort_id}::{donor_raw}::{tissue_type}::{lesion_raw}"

            if len(row_idx) > 0 and int(row_idx[-1] - row_idx[0] + 1) == len(row_idx):
                sub_x = source_mat[int(row_idx[0]) : int(row_idx[-1]) + 1, :]
            else:
                sub_x = source_mat[row_idx, :]
            mat = sub_x.tocsr() if sp.issparse(sub_x) else sp.csr_matrix(np.asarray(sub_x))
            if value_scale == "raw_counts":
                mat = _verify_and_cast_raw_counts(mat, library_uid=library_uid)
            else:
                mat = mat.astype(np.float64, copy=False).tocsr()

            barcodes = grp_ordered["_orig_barcode"].astype(str).to_numpy(dtype=object)
            clean_obs = grp_ordered.drop(columns=["_orig_barcode"]).reset_index(drop=True)
            clean_obs.index = pd.Index(barcodes, name="barcode")
            yield RawLibraryData(
                cohort_id=cohort_id,
                donor_uid=donor_uid,
                tissue_type=tissue_type,
                lesion_uid=lesion_uid,
                library_uid=library_uid,
                barcodes=barcodes,
                gene_ids=gene_ids.copy(),
                gene_symbols=gene_symbols.copy(),
                matrix=mat,
                value_scale=value_scale,
                has_raw_library_features=has_raw_library_features,
                source_format="h5ad_backed",
                obs_metadata=clean_obs,
                source_paths=(str(resolved_p),),
            )


def load_raw_libraries_for_predict(**kwargs: Any) -> List[RawLibraryData]:
    """Materialize libraries from `iter_raw_libraries_for_predict` (convenience wrapper)."""
    return list(iter_raw_libraries_for_predict(**kwargs))


# ---------------------------------------------------------------------------
# 3. End-to-End Frozen Inference Pipeline
# ---------------------------------------------------------------------------

def _resolve_lineage_bundles(
    model_bundle: Path,
    *,
    stage: str,
    repo_root: Path,
) -> Dict[str, Tuple[PredictorT, Dict[str, Any]]]:
    """Load either a single predictor bundle directory OR a parent directory of per-lineage bundles."""
    p = model_bundle.resolve()
    if (p / BUNDLE_MANIFEST_NAME).is_file():
        pred, man = load_predictor_bundle(p, stage=stage, repo_root=repo_root)
        lin = str(man.get("lineage", "Myeloid"))
        return {lin: (pred, man)}

    loaded: Dict[str, Tuple[PredictorT, Dict[str, Any]]] = {}
    for sub in sorted(p.iterdir()):
        if sub.is_dir() and (sub / BUNDLE_MANIFEST_NAME).is_file():
            pred, man = load_predictor_bundle(sub, stage=stage, repo_root=repo_root)
            lin = str(man.get("lineage", sub.name))
            loaded[lin] = (pred, man)
    if not loaded:
        raise FileNotFoundError(f"No valid predictor bundle ({BUNDLE_MANIFEST_NAME}) found under {p}")
    return loaded


def _clean_json_val(v: Any) -> Any:
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 8)
    if isinstance(v, dict):
        return {k: _clean_json_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean_json_val(x) for x in v]
    return v


def compute_paired_mlp_pca_gene_attribution(
    predictor: PredictorT,
    bag: BagExpressionInput,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Exact active-ReLU local-linear PCA operator gene attributions for `PairedMLP` (`w_eff = (w2 * active) @ w1`)."""
    gene_w_accum: Dict[str, float] = {}
    gene_attr_accum: Dict[str, float] = {}
    n_mem = float(max(1, len(predictor.members)))

    for mem in predictor.members:
        if mem.pca_encoder is None or not hasattr(mem.model, "fc1") or not hasattr(mem.model, "fc2"):
            return {}, {}
        tr = mem.pca_encoder.transform_bag(bag, return_z_observed=True)
        if not tr.gate_passed or tr.embeddings is None:
            return {}, {}
        emb = np.asarray(tr.embeddings, dtype=np.float64)
        mean_x = np.mean(emb, axis=0)
        w1 = mem.model.fc1.weight.detach().cpu().numpy().astype(np.float64)  # (H, D)
        b1 = mem.model.fc1.bias.detach().cpu().numpy().astype(np.float64)  # (H,)
        w2 = mem.model.fc2.weight.detach().cpu().numpy().astype(np.float64).reshape(-1)  # (H,)
        active = ((w1 @ mean_x + b1) > 0.0).astype(np.float64)
        w_eff = (w2 * active) @ w1  # (D,)
        uniform_a = np.full((emb.shape[0],), 1.0 / float(max(1, emb.shape[0])), dtype=np.float64)
        gw, ga = mem.pca_encoder.compute_exact_gene_attribution(
            tr,
            cell_weights=uniform_a,
            w_proj=w_eff.reshape(1, -1),
            beta=np.asarray([1.0], dtype=np.float64),
        )
        for g, val in gw.items():
            gene_w_accum[g] = gene_w_accum.get(g, 0.0) + float(val) / n_mem
        for g, val in ga.items():
            gene_attr_accum[g] = gene_attr_accum.get(g, 0.0) + float(val) / n_mem
    return gene_w_accum, gene_attr_accum


def _compute_cell_phi_gene_attribution(
    bag: BagExpressionInput,
    predictor: PredictorT,
    cell_contributions: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Actual-operator cell-contribution weighted gene attribution when exact linear PCA operator is unavailable (e.g. scGPT)."""
    axis_union = sorted(set().union(*(m.train_axis_genes for m in predictor.members)))
    if not axis_union:
        return {}, {}
    x_log, obs_genes, _ = normalize_bag_on_gene_axis(bag, axis_union, scale_factor=10000.0)
    if len(obs_genes) == 0:
        return {}, {}
    phi = np.asarray(cell_contributions, dtype=np.float64).ravel()
    phi_centered = phi - float(np.mean(phi))
    raw_attr = np.asarray(phi_centered @ x_log, dtype=np.float64).ravel()
    n_c = float(max(1, bag.n_cells))
    raw_w = raw_attr / n_c
    gene_attr = {g: float(v) for g, v in zip(obs_genes, raw_attr)}
    gene_w = {g: float(v) for g, v in zip(obs_genes, raw_w)}
    return gene_w, gene_attr


def _verify_scgpt_checkpoint_integrity(
    scgpt_enc: ScGPTDeterministicEncoder,
    *,
    bundles: Mapping[str, Tuple[PredictorT, Dict[str, Any]]],
    repo_root: Path,
    stage: str,
) -> Dict[str, str]:
    """Strictly verify loaded scGPT `best_model.pt`, `vocab.json`, `args.json`, & `spec_sha` against manifest AND every bundle."""
    ckpt_sha = str(scgpt_enc.ckpt_sha256)
    vocab_sha = str(scgpt_enc.vocab_sha256)
    args_sha = str(scgpt_enc.args_sha256)
    spec_sha = str(scgpt_enc.representation_spec_sha256())

    # 1. Verify against repo frozen weights manifest (all 3 locked files: best_model.pt, vocab.json, args.json!)
    weights_man_p = repo_root / "artifacts" / "m4" / "scgpt_weights_manifest.json"
    if weights_man_p.is_file():
        with guarded_open(weights_man_p, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
            wman = json.loads(fh.read().decode("utf-8"))
        files_map = wman.get("files", {})
        for fname, actual in (
            ("best_model.pt", ckpt_sha),
            ("vocab.json", vocab_sha),
            ("args.json", args_sha),
        ):
            entry = files_map.get(fname)
            exp_sha = entry.get("sha256") if isinstance(entry, dict) else None
            if not exp_sha or actual != str(exp_sha):
                raise ValueError(
                    f"scGPT {fname} SHA-256 mismatch vs {weights_man_p}: expected={exp_sha}, actual={actual}"
                )

    # 2. REQUIRE all 4 pins on EVERY loaded scGPT bundle manifest (zero optional unpinned fallback!)
    for lin, (pred, man) in bundles.items():
        if not (pred.representation.startswith("scGPT") or str(man.get("representation", "")).startswith("scGPT")):
            continue
        for pin_key, actual in (
            ("scgpt_ckpt_sha256", ckpt_sha),
            ("scgpt_vocab_sha256", vocab_sha),
            ("scgpt_args_sha256", args_sha),
            ("scgpt_representation_spec_sha256", spec_sha),
        ):
            pinned = man.get(pin_key)
            if not isinstance(pinned, str) or len(pinned) != 64:
                raise ValueError(
                    f"Unpinned scGPT bundle rejected for lineage={lin}: missing mandatory {pin_key}!"
                )
            if pinned != actual:
                raise ValueError(
                    f"scGPT {pin_key} mismatch for frozen bundle lineage={lin}: expected={pinned}, actual={actual}"
                )
    return {
        "scgpt_ckpt_sha256": ckpt_sha,
        "scgpt_vocab_sha256": vocab_sha,
        "scgpt_args_sha256": args_sha,
        "scgpt_representation_spec_sha256": spec_sha,
    }


def paired_tissue_readouts(predictions: pd.DataFrame) -> List[Dict[str, Any]]:
    """Average technical replicates within lesions, then lesions within patient and tissue."""
    if predictions.empty:
        return []
    scored = predictions.loc[~predictions["is_abstained"].astype(bool)]
    if not np.isfinite(scored["s_bar"].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite score in a non-abstained bag")
    lesions = scored.groupby(["donor_uid", "lineage", "tissue_type", "lesion_uid"])["s_bar"].mean()
    patients = lesions.groupby(level=["donor_uid", "lineage", "tissue_type"]).mean().unstack("tissue_type")
    patients = patients.reindex(columns=["PT", "LM", "NC", "NL"]).dropna(subset=["PT", "LM"])
    rows = []
    for (donor, lineage), tissue in patients.iterrows():
        d_t = float(tissue.LM - tissue.PT)
        d_n = float(tissue.NL - tissue.NC)
        rows.append({
            "donor_uid": str(donor),
            "lineage": str(lineage),
            "s_bar_PT": float(tissue.PT),
            "s_bar_LM": float(tissue.LM),
            "D_T": d_t,
            "direction": "LM>PT" if d_t > 1e-12 else ("PT>LM" if d_t < -1e-12 else "TIE"),
            "D_N": d_n,
            "D_T_minus_D_N": d_t - d_n,
            "D_T_minus_abs_D_N": d_t - abs(d_n),
        })
    return rows


def run_frozen_prediction(
    *,
    input_path: Path,
    model_bundle: Path,
    output_dir: Path,
    fmt: str = "auto",
    metadata_path: Optional[Path] = None,
    stage: str = "M4_TIER2",
    repo_root: Optional[Path] = None,
    scgpt_pretrained_dir: Optional[Path] = None,
    cohort_id: str = "NEW_COHORT",
    donor_uid: Optional[str] = None,
    tissue_type: str = "UNKNOWN",
    lesion_uid: Optional[str] = None,
    library_uid: Optional[str] = None,
    value_scale: Optional[str] = None,
    has_raw_library_features: Optional[bool] = None,
    barcode_col: str = "barcode",
    cohort_col: str = "cohort_id",
    donor_col: str = "donor_uid",
    tissue_col: str = "tissue_type",
    lesion_col: str = "lesion_uid",
    library_col: str = "library_uid",
    orientation: str = "genes_by_cells",
    matrix_source: str = "X",
    gene_id_col: Optional[str] = None,
    gene_symbol_col: Optional[str] = None,
    enable_scrublet: bool = True,
    min_gate_axis_coverage: Optional[float] = None,
    min_genes_nuclear: Optional[int] = None,
    min_pure_bag_cells: Optional[int] = None,
    skip_hgnc_alignment: bool = False,
    allow_non_canonical_overrides: bool = False,
) -> Dict[str, Any]:
    """Run full frozen CRLM V2.7 inference (Read -> Align -> Mask -> QC -> M2 Gate -> Predict -> Export)."""
    configure_deterministic_fp32()
    root = (repo_root or _default_repo_root()).resolve()

    # Record & guard any non-canonical preprocessing overrides (frozen CLI immutability!)
    non_canonical_overrides: List[str] = []
    if not enable_scrublet:
        non_canonical_overrides.append("enable_scrublet=False")
    if min_gate_axis_coverage is not None:
        non_canonical_overrides.append(f"min_gate_axis_coverage={min_gate_axis_coverage}")
    if min_genes_nuclear is not None:
        non_canonical_overrides.append(f"min_genes_nuclear={min_genes_nuclear}")
    if min_pure_bag_cells is not None:
        non_canonical_overrides.append(f"min_pure_bag_cells={min_pure_bag_cells}")
    if skip_hgnc_alignment:
        non_canonical_overrides.append("skip_hgnc_alignment=True")

    if non_canonical_overrides and not allow_non_canonical_overrides:
        raise ValueError(
            "Refusing unrecorded non-canonical preprocessing overrides on frozen inference CLI: "
            f"{non_canonical_overrides}. Pass --allow-non-canonical-overrides explicitly to opt in "
            "(results will be permanently tagged NON_CANONICAL_OVERRIDE)."
        )
    preprocessing_mode = "NON_CANONICAL_OVERRIDE" if non_canonical_overrides else "CANONICAL"

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen predictor bundle(s) & verify scGPT checkpoint SHA-256 if required
    bundles = _resolve_lineage_bundles(model_bundle, stage=stage, repo_root=root)

    need_scgpt = any(pred.representation.startswith("scGPT") for pred, _ in bundles.values())
    scgpt_enc: Optional[ScGPTDeterministicEncoder] = None
    scgpt_verified_hashes: Dict[str, str] = {}
    if need_scgpt:
        pdir = scgpt_pretrained_dir or (root / "artifacts" / "v2_cache" / "pretrained" / "scgpt_human")
        scgpt_enc = ScGPTDeterministicEncoder.from_pretrained_dir(pdir, stage=stage, repo_root=root)
        scgpt_verified_hashes = _verify_scgpt_checkpoint_integrity(
            scgpt_enc, bundles=bundles, repo_root=root, stage=stage
        )

    # 2. Load static M0 configs (HGNC aligner, G_gate, frozen M2 lineage gate)
    aligner = (
        None
        if skip_hgnc_alignment
        else HGNCAligner.from_parquet(root / "configs" / "hgnc_canonical_v2026.parquet", stage=stage)
    )
    gate_axis = load_gate_axis_genes(root / "configs" / "gate_axis_g_gate.txt", stage=stage)
    gate_cfg = load_frozen_lineage_gate_config(root / "configs" / "frozen_lineage_gate.yaml", stage=stage)
    if min_gate_axis_coverage is not None:
        gate_cfg = json.loads(json.dumps(gate_cfg))
        gate_cfg["normalization"]["min_gate_axis_coverage"] = float(min_gate_axis_coverage)
    if min_pure_bag_cells is not None:
        gate_cfg = json.loads(json.dumps(gate_cfg))
        gate_cfg["steps"]["step4_purity_margin"]["min_pure_bag_cells"] = int(min_pure_bag_cells)

    # 3. Stream raw physical libraries lazily from any of the 4 formats (zero full-dataset H5AD list!)
    raw_libs_iter = iter_raw_libraries_for_predict(
        input_path=input_path,
        fmt=fmt,
        stage=stage,
        repo_root=root,
        metadata_path=metadata_path,
        cohort_id=cohort_id,
        donor_uid=donor_uid,
        tissue_type=tissue_type,
        lesion_uid=lesion_uid,
        library_uid=library_uid,
        value_scale=value_scale,
        has_raw_library_features=has_raw_library_features,
        barcode_col=barcode_col,
        cohort_col=cohort_col,
        donor_col=donor_col,
        tissue_col=tissue_col,
        lesion_col=lesion_col,
        library_col=library_col,
        orientation=orientation,
        matrix_source=matrix_source,
        gene_id_col=gene_id_col,
        gene_symbol_col=gene_symbol_col,
    )

    pred_rows: List[Dict[str, Any]] = []
    cell_rows: List[Dict[str, Any]] = []
    gene_rows: List[Dict[str, Any]] = []
    n_libraries_seen = 0

    for raw_lib in raw_libs_iter:
        n_libraries_seen += 1
        if aligner is not None:
            aligned = align_library_to_hgnc(raw_lib, aligner, verify_cp10k_sum=(raw_lib.value_scale == "log1p_cp10k"))
        else:
            import scipy.sparse as sp
            from crlm_v2.io.hgnc_aligner import AlignedLibraryData

            mat_aligned = raw_lib.matrix.tocsr()
            if raw_lib.value_scale == "log1p_cp10k":
                lin_data = np.expm1(mat_aligned.data.astype(np.float64, copy=False))
                mat_aligned = sp.csr_matrix(
                    (lin_data, mat_aligned.indices.copy(), mat_aligned.indptr.copy()),
                    shape=mat_aligned.shape,
                    dtype=np.float64,
                )
                out_scale = "linear_cp10k"
            elif raw_lib.value_scale == "linear_cp10k":
                out_scale = "linear_cp10k"
            else:
                out_scale = "raw_counts"

            aligned = AlignedLibraryData(
                cohort_id=raw_lib.cohort_id,
                donor_uid=raw_lib.donor_uid,
                tissue_type=raw_lib.tissue_type,
                lesion_uid=raw_lib.lesion_uid,
                library_uid=raw_lib.library_uid,
                barcodes=raw_lib.barcodes,
                genes=raw_lib.gene_symbols.astype(object),
                matrix=mat_aligned,
                value_scale=out_scale,
                has_raw_library_features=raw_lib.has_raw_library_features,
                source_format=raw_lib.source_format,
                obs_metadata=raw_lib.obs_metadata,
            )

        mask = compute_library_mask(aligned)
        is_raw = aligned.value_scale == "raw_counts"
        qc_cfg = LibraryQCConfig(
            min_gate_axis_coverage=float(gate_cfg["normalization"].get("min_gate_axis_coverage", 0.80)),
            min_genes_nuclear=int(min_genes_nuclear) if min_genes_nuclear is not None else 250,
            scrublet_enabled=bool(enable_scrublet and is_raw),
            apply_mt_filter=False,
        )
        qc_res = run_library_qc(aligned, mask, gate_axis_genes=gate_axis, config=qc_cfg)
        m2_res = run_m2_lineage_gate(
            aligned,
            mask,
            qc_res,
            gate_axis_genes=gate_axis,
            gate_cfg=gate_cfg,
            matrix_is_qc_pass_subset=False,
        )

        # Score every lineage for which a frozen bundle was loaded
        for lin in sorted(bundles.keys()):
            predictor, man = bundles[lin]

            # Build BagExpressionInput (or PanImmune pooled bag)
            if lin == "PanImmune":
                pure_idx_parts = [
                    m2_res.bag_summaries[sub_l].pure_cell_indices
                    for sub_l in CANONICAL_LINEAGES
                    if m2_res.bag_summaries[sub_l].n_pure_cells > 0
                ]
                pure_idx = np.concatenate(pure_idx_parts) if pure_idx_parts else np.zeros(0, dtype=np.int64)
                pure_idx = np.sort(pure_idx)
                n_pure = int(pure_idx.size)
                min_cells = int(gate_cfg["steps"]["step4_purity_margin"]["min_pure_bag_cells"])
                is_elig = n_pure >= min_cells
                bag_status = "ELIGIBLE" if is_elig else "ABSTAIN_LOW_CELL_COUNT"
                u_rate = float(
                    np.nanmean([m2_res.bag_summaries[sub_l].ambiguity_rate_u for sub_l in CANONICAL_LINEAGES])
                )
            else:
                bsum = m2_res.bag_summaries[lin]
                pure_idx = bsum.pure_cell_indices
                n_pure = int(bsum.n_pure_cells)
                is_elig = bool(bsum.is_eligible)
                bag_status = str(bsum.bag_status)
                u_rate = float(bsum.ambiguity_rate_u)

            uncertainty_flags: List[str] = []
            if mask.mask_mode == MASK_MODE_CONSERVATIVE_NONZERO:
                uncertainty_flags.append("UNKNOWN_ZERO_MASK_ACTIVE")
            if np.isfinite(u_rate) and u_rate > 0.20:
                uncertainty_flags.append("HIGH_LINEAGE_AMBIGUITY_U")
            if is_elig and n_pure < 100:
                uncertainty_flags.append("LOW_CELL_COUNT_BORDERLINE")

            if not is_elig:
                pred_rows.append(
                    {
                        "cohort_id": aligned.cohort_id,
                        "donor_uid": aligned.donor_uid,
                        "tissue_type": aligned.tissue_type,
                        "lesion_uid": aligned.lesion_uid,
                        "library_uid": aligned.library_uid,
                        "source_format": aligned.source_format,
                        "lineage": lin,
                        "model_name": predictor.model_name,
                        "representation": predictor.representation,
                        "mask_mode": mask.mask_mode,
                        "gate_axis_cov": float(m2_res.gate_axis_cov),
                        "n_raw_barcodes": int(m2_res.n_raw_barcodes),
                        "n_qc_pass": int(m2_res.n_qc_pass),
                        "n_pure_cells": n_pure,
                        "ambiguity_rate_u": u_rate,
                        "is_abstained": True,
                        "abstain_reason": bag_status,
                        "s_bar": float("nan"),
                        "p_T": float("nan"),
                        "y_hat_0": -1,
                        "call_at_0": "ABSTAINED",
                        "y_hat_sens75": -1,
                        "call_at_sens75": "ABSTAINED",
                        "tau_raw_0": float(predictor.tau_raw_0),
                        "tau_raw_sens75": float(predictor.tau_raw_sens75),
                        "member_score_std": float("nan"),
                        "preprocessing_mode": preprocessing_mode,
                        "gene_attribution_method": "NONE_ABSTAINED",
                        "uncertainty_flags": "|".join(uncertainty_flags),
                        "inference_ms": 0.0,
                    }
                )
                continue

            bag = BagExpressionInput(
                cohort_id=aligned.cohort_id,
                donor_uid=aligned.donor_uid,
                tissue_type=aligned.tissue_type,
                lesion_uid=aligned.lesion_uid,
                library_uid=aligned.library_uid,
                lineage=lin,
                barcodes=aligned.barcodes[pure_idx].astype(object),
                genes=aligned.genes.astype(object),
                matrix=aligned.matrix[pure_idx, :].tocsr(),
                value_scale=aligned.value_scale,
                measured_genes=mask.measured_genes,
                is_eligible=True,
                bag_status="ELIGIBLE",
                mask_sha256=mask.mask_sha256,
            )

            p_res: BagPredictionResult = predictor.predict_bag(
                bag,
                scgpt_encoder=scgpt_enc,
                compute_gene_attribution=True,
            )

            # Resolve actual-operator gene attributions:
            # - exact linear operator for linear PCA MILs
            # - exact active-ReLU local-linear PCA operator for PairedMLP
            # - actual-operator cell-phi weighted expression attribution for non-linear scGPT
            eff_gene_attr = p_res.gene_attributions
            eff_gene_w = p_res.gene_weights
            if p_res.is_abstained:
                gene_attr_method = "NONE_ABSTAINED"
            elif eff_gene_attr is not None and eff_gene_w is not None:
                gene_attr_method = "exact_linear_operator_pca"
            elif predictor.representation.startswith("PCA") and predictor.model_name == "PairedMLP":
                eff_gene_w, eff_gene_attr = compute_paired_mlp_pca_gene_attribution(predictor, bag)
                gene_attr_method = "exact_local_linear_pca_mlp"
            elif p_res.cell_contributions is not None:
                eff_gene_w, eff_gene_attr = _compute_cell_phi_gene_attribution(
                    bag, predictor, p_res.cell_contributions
                )
                gene_attr_method = (
                    "actual_operator_cell_phi_cov_scgpt"
                    if predictor.representation.startswith("scGPT")
                    else "actual_operator_cell_phi_cov_nonlinear"
                )
            else:
                gene_attr_method = "UNAVAILABLE"

            mem_std = (
                float(np.std(p_res.member_raw_scores, ddof=1))
                if (p_res.member_raw_scores is not None and len(p_res.member_raw_scores) >= 2)
                else float("nan")
            )
            if np.isfinite(mem_std) and mem_std > 1.0:
                uncertainty_flags.append("HIGH_ENSEMBLE_SPREAD")
            if p_res.is_abstained:
                uncertainty_flags.append(f"MODEL_ABSTAINED:{p_res.abstain_reason}")
            if non_canonical_overrides:
                uncertainty_flags.append("NON_CANONICAL_PREPROCESSING_OVERRIDE")

            call_0 = "ABSTAINED" if p_res.is_abstained else ("CRLM-like" if p_res.y_hat_0 == 1 else "Primary-like")
            call_75 = "ABSTAINED" if p_res.is_abstained else ("CRLM-like" if p_res.y_hat_sens75 == 1 else "Primary-like")

            pred_rows.append(
                {
                    "cohort_id": bag.cohort_id,
                    "donor_uid": bag.donor_uid,
                    "tissue_type": bag.tissue_type,
                    "lesion_uid": bag.lesion_uid,
                    "library_uid": bag.library_uid,
                    "source_format": aligned.source_format,
                    "lineage": lin,
                    "model_name": predictor.model_name,
                    "representation": predictor.representation,
                    "mask_mode": mask.mask_mode,
                    "gate_axis_cov": float(m2_res.gate_axis_cov),
                    "n_raw_barcodes": int(m2_res.n_raw_barcodes),
                    "n_qc_pass": int(m2_res.n_qc_pass),
                    "n_pure_cells": n_pure,
                    "ambiguity_rate_u": u_rate,
                    "is_abstained": bool(p_res.is_abstained),
                    "abstain_reason": p_res.abstain_reason or "",
                    "s_bar": float(p_res.s_bar),
                    "p_T": float(p_res.p_T),
                    "y_hat_0": -1 if p_res.y_hat_0 is None else int(p_res.y_hat_0),
                    "call_at_0": call_0,
                    "y_hat_sens75": -1 if p_res.y_hat_sens75 is None else int(p_res.y_hat_sens75),
                    "call_at_sens75": call_75,
                    "tau_raw_0": float(predictor.tau_raw_0),
                    "tau_raw_sens75": float(predictor.tau_raw_sens75),
                    "mean_beta0": float(p_res.mean_beta0) if p_res.mean_beta0 is not None else float("nan"),
                    "member_score_std": mem_std,
                    "preprocessing_mode": preprocessing_mode,
                    "gene_attribution_method": gene_attr_method,
                    "uncertainty_flags": "|".join(uncertainty_flags),
                    "inference_ms": float(p_res.inference_ms),
                }
            )

            if not p_res.is_abstained and p_res.cell_contributions is not None and p_res.mean_attention_weights is not None:
                for bc, a_c, phi_c in zip(bag.barcodes, p_res.mean_attention_weights, p_res.cell_contributions):
                    cell_rows.append(
                        {
                            "library_uid": bag.library_uid,
                            "donor_uid": bag.donor_uid,
                            "tissue_type": bag.tissue_type,
                            "lineage": lin,
                            "barcode": str(bc),
                            "attention_weight": float(a_c),
                            "cell_contribution_phi": float(phi_c),
                        }
                    )

            if not p_res.is_abstained and eff_gene_attr is not None and eff_gene_w is not None:
                for g in sorted(eff_gene_attr.keys()):
                    gene_rows.append(
                        {
                            "library_uid": bag.library_uid,
                            "donor_uid": bag.donor_uid,
                            "tissue_type": bag.tissue_type,
                            "lineage": lin,
                            "gene": g,
                            "gene_attribution_method": gene_attr_method,
                            "operator_gene_weight": float(eff_gene_w[g]),
                            "gene_attribution": float(eff_gene_attr[g]),
                        }
                    )

    preds_df = pd.DataFrame(pred_rows)
    cells_df = pd.DataFrame(
        cell_rows,
        columns=[
            "library_uid",
            "donor_uid",
            "tissue_type",
            "lineage",
            "barcode",
            "attention_weight",
            "cell_contribution_phi",
        ],
    )
    genes_df = pd.DataFrame(
        gene_rows,
        columns=[
            "library_uid",
            "donor_uid",
            "tissue_type",
            "lineage",
            "gene",
            "gene_attribution_method",
            "operator_gene_weight",
            "gene_attribution",
        ],
    )

    paired_readouts = paired_tissue_readouts(preds_df)

    csv_path = validate_path_access(out_dir / "predictions_summary.csv", stage=stage, mode="wb", repo_root=root)
    preds_df.to_csv(csv_path, index=False)

    cells_path = validate_path_access(out_dir / "cell_contributions.parquet", stage=stage, mode="wb", repo_root=root)
    cells_df.to_parquet(cells_path, index=False)

    genes_path = validate_path_access(out_dir / "gene_attributions.csv", stage=stage, mode="wb", repo_root=root)
    genes_df.to_csv(genes_path, index=False)

    summary_payload = _clean_json_val(
        {
            "schema_version": "2.7.0",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "input_path": str(input_path.resolve()),
            "format": infer_input_format(input_path) if fmt == "auto" else fmt,
            "model_bundle": str(model_bundle.resolve()),
            "canonical_preprocessing": len(non_canonical_overrides) == 0,
            "preprocessing_mode": preprocessing_mode,
            "non_canonical_overrides": list(non_canonical_overrides),
            "scgpt_verified_hashes": scgpt_verified_hashes,
            "n_libraries": int(n_libraries_seen),
            "n_bag_evaluations": int(len(preds_df)),
            "n_bags_predicted": int((~preds_df["is_abstained"].astype(bool)).sum()) if len(preds_df) else 0,
            "n_cell_contribution_rows": int(len(cells_df)),
            "n_gene_attribution_rows": int(len(genes_df)),
            "predictions": preds_df.to_dict(orient="records"),
            "task_b_paired_readouts": paired_readouts,
        }
    )
    json_path = out_dir / "predictions_summary.json"
    with guarded_open(json_path, "w", stage=stage, repo_root=root, encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return summary_payload


def build_predict_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crlm-v2 predict",
        description="Unified frozen CRLM V2.7 inference CLI supporting 10x MTX, 10x/Xenium H5, pooled CSV/TXT+meta, and backed H5AD.",
    )
    p.add_argument("--input", type=Path, required=True, help="Input 10x MTX dir, .h5 file, pooled .csv/.txt[.gz], or .h5ad file")
    p.add_argument("--model-bundle", type=Path, required=True, help="Frozen predictor bundle directory (single lineage or parent dir)")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for predictions, cell contributions, and gene attributions")
    p.add_argument("--format", choices=["auto", "10x_mtx", "10x_h5", "pooled_csv", "h5ad"], default="auto")
    p.add_argument("--metadata", type=Path, default=None, help="Cell metadata CSV/TSV (required for pooled_csv)")
    p.add_argument("--stage", default="M4_TIER2", help="Firewall stage (default: M4_TIER2)")
    p.add_argument("--repo-root", type=Path, default=None)
    p.add_argument("--scgpt-pretrained-dir", type=Path, default=None)
    p.add_argument("--cohort-id", default="NEW_COHORT")
    p.add_argument("--donor-uid", default=None)
    p.add_argument("--tissue-type", default="UNKNOWN")
    p.add_argument("--lesion-uid", default=None)
    p.add_argument("--library-uid", default=None)
    p.add_argument("--value-scale", choices=["raw_counts", "log1p_cp10k", "linear_cp10k"], default=None)
    p.add_argument("--has-raw-library-features", dest="has_raw_library_features", action="store_true", default=None)
    p.add_argument("--no-raw-library-features", dest="has_raw_library_features", action="store_false")
    p.add_argument("--barcode-col", default="barcode")
    p.add_argument("--cohort-col", default="cohort_id")
    p.add_argument("--donor-col", default="donor_uid")
    p.add_argument("--tissue-col", default="tissue_type")
    p.add_argument("--lesion-col", default="lesion_uid")
    p.add_argument("--library-col", default="library_uid")
    p.add_argument("--orientation", choices=["genes_by_cells", "cells_by_genes"], default="genes_by_cells")
    p.add_argument("--matrix-source", default="X")
    p.add_argument("--gene-id-col", default=None)
    p.add_argument("--gene-symbol-col", default=None)
    p.add_argument("--no-scrublet", action="store_true", help="Non-canonical override: disable Scrublet doublet filter")
    p.add_argument("--min-gate-axis-coverage", type=float, default=None, help="Non-canonical override: custom G_gate coverage")
    p.add_argument("--min-genes-nuclear", type=int, default=None, help="Non-canonical override: custom min nuclear genes")
    p.add_argument("--min-pure-bag-cells", type=int, default=None, help="Non-canonical override: custom min pure bag cells")
    p.add_argument("--skip-hgnc-alignment", action="store_true", help="Non-canonical override: skip HGNC canonical alignment")
    p.add_argument(
        "--allow-non-canonical-overrides",
        action="store_true",
        help="Explicit opt-in required when using any non-canonical preprocessing override (permanently logged).",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_predict_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = run_frozen_prediction(
        input_path=args.input,
        model_bundle=args.model_bundle,
        output_dir=args.output_dir,
        fmt=args.format,
        metadata_path=args.metadata,
        stage=args.stage,
        repo_root=args.repo_root,
        scgpt_pretrained_dir=args.scgpt_pretrained_dir,
        cohort_id=args.cohort_id,
        donor_uid=args.donor_uid,
        tissue_type=args.tissue_type,
        lesion_uid=args.lesion_uid,
        library_uid=args.library_uid,
        value_scale=args.value_scale,
        has_raw_library_features=args.has_raw_library_features,
        barcode_col=args.barcode_col,
        cohort_col=args.cohort_col,
        donor_col=args.donor_col,
        tissue_col=args.tissue_col,
        lesion_col=args.lesion_col,
        library_col=args.library_col,
        orientation=args.orientation,
        matrix_source=args.matrix_source,
        gene_id_col=args.gene_id_col,
        gene_symbol_col=args.gene_symbol_col,
        enable_scrublet=not args.no_scrublet,
        min_gate_axis_coverage=args.min_gate_axis_coverage,
        min_genes_nuclear=args.min_genes_nuclear,
        min_pure_bag_cells=args.min_pure_bag_cells,
        skip_hgnc_alignment=args.skip_hgnc_alignment,
        allow_non_canonical_overrides=bool(args.allow_non_canonical_overrides),
    )
    print(
        f"[crlm-v2 predict] format={summary['format']} libs={summary['n_libraries']} "
        f"predicted={summary['n_bags_predicted']}/{summary['n_bag_evaluations']} "
        f"cells={summary['n_cell_contribution_rows']} genes={summary['n_gene_attribution_rows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

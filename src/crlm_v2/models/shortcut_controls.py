"""Shortcut negative controls: Composition-Only, Technical-Only, and MissingMask-Only.

Implements V2.7 Master Specification §1.3 item 6 & Part 04 §1:
1. `Composition-Only`: cell-count, major-lineage gate fate proportions, and frozen three-valued
   subpopulation proportions ONLY (ZERO continuous biological expression features!).
2. `Technical-Only`: single-library & bag technical QC statistics ONLY (`n_genes`, barcode counts,
   `gate_axis_cov`, `ambiguity_rate_u`, QC pass rate; ZERO continuous biological expression features!).
3. `MissingMask-Only`: binary measured-gene indicator vector `m_g(b) in {0, 1}` ONLY (strictly
   constructed from the inner training fold `T_k` universe; handles zero-variance constant masks
   cleanly via weighted prior fallback with zero leakage).

All 3 controls train inside the EXACT same outer & inner donor splits (`donor_splits.json`), use
Task A hierarchical tumor lesion weights, derive all seeds via `derive_seed32("sklearn_logreg", ...)`,
and produce inner-OOF Platt calibrated probabilities + dual working points (`0.0` and `sens75`).
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from crlm_v2.encoders.fold_pca import BagExpressionInput, normalize_bag_on_gene_axis
from crlm_v2.infra.determinism import derive_seed32
from crlm_v2.infra.firewall import guarded_open, validate_path_access
from crlm_v2.models.classical_ml import build_l2_logreg
from crlm_v2.models.fit_operator import (
    BagMeta,
    BagPredictionResult,
    GAMMA_TIE_TOL,
    MODEL_STATUS_DEGENERATE,
    MODEL_STATUS_OK,
    PlattCalibrator,
    SENS_FEASIBILITY_MIN,
    TARGET_MATCHED_SENS,
    _bag_meta,
    _build_inner_splits_for_T,
    _check_dual_class_gate,
    compute_lesion_weights,
    compute_oof_matched_sensitivity_threshold,
    fit_regularized_platt,
)
from crlm_v2.qc.kleene_predicates import (
    KleeneTruth,
    evaluate_predicate_spec,
    kleene_all_vec,
    score_marker_set,
)


SHORTCUT_CONTROL_NAMES: Tuple[str, ...] = (
    "Composition-Only",
    "Technical-Only",
    "MissingMask-Only",
)

_CANONICAL_FATE_PROPS: Tuple[str, ...] = (
    "pure_T_NK",
    "pure_Myeloid",
    "pure_B_Plasma",
    "ambiguous_T_NK",
    "ambiguous_Myeloid",
    "ambiguous_B_Plasma",
    "doublet_veto",
    "low_signal_unassigned",
    "excluded_epi",
    "excluded_strendo",
    "excluded_mast",
    "excluded_neu",
    "excluded_neu_hla_low",
)


def load_frozen_subpop_config(
    repo_root: Path,
    *,
    stage: str = "M4_TIER2",
) -> Dict[str, Any]:
    cfg_path = (repo_root / "configs" / "frozen_subpop_gates.yaml").resolve()
    with guarded_open(cfg_path, "rb", stage=stage, repo_root=repo_root, compute_sha256=True) as fh:
        return yaml.safe_load(fh.read().decode("utf-8"))


def assign_three_valued_subpop_labels(
    bag: BagExpressionInput,
    subpop_cfg: Mapping[str, Any],
    *,
    gate_axis_genes: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Dict[str, bool], List[str]]:
    """Assign each cell in `bag` to a frozen Kleene canonical subpopulation or `'subpop_ambiguous'`.

    Strict three-valued logic: if ANY sibling competitive marker set is unmeasured (`UNKNOWN/NaN`),
    the competitive margin `S_winner - max_{other != winner} S_other` is `UNKNOWN` so all cells
    remain `'subpop_ambiguous'` and `eff_meas[sp]` is False (never dropping unmeasured siblings).
    """
    n_cells = bag.n_cells
    lin_cfg = subpop_cfg.get("lineages", {}).get(bag.lineage)
    if lin_cfg is None or n_cells == 0:
        return np.full(n_cells, "subpop_ambiguous", dtype=object), {}, []

    siblings: List[str] = list(lin_cfg["sibling_competitive_subpops"])
    marker_specs: Mapping[str, Any] = lin_cfg["marker_sets"]
    subpop_defs: Mapping[str, Any] = lin_cfg["subpopulations"]
    min_comp = float(lin_cfg.get("min_competitive_score", 0.50))
    sib_margin = float(lin_cfg.get("sibling_margin", 0.20))

    # Normalize strictly over single-library measured genes on static G_gate (zero cross-bag leakage)
    bag_avail = bag.measured_genes & set(str(g) for g in bag.genes)
    if gate_axis_genes is not None:
        norm_axis = [str(g) for g in gate_axis_genes if str(g) in bag_avail]
    else:
        norm_axis = sorted(bag_avail)
    if not norm_axis:
        return (
            np.full(n_cells, "subpop_ambiguous", dtype=object),
            {sp_name: False for sp_name in siblings},
            siblings,
        )

    x_log, obs_genes, _ = normalize_bag_on_gene_axis(bag, norm_axis, scale_factor=10000.0)
    gene_to_idx = {g: i for i, g in enumerate(obs_genes)}
    obs_set = set(obs_genes)

    marker_res = {}
    for ms_name, ms_spec in marker_specs.items():
        marker_res[ms_name] = score_marker_set(
            matrix=x_log,
            gene_to_idx=gene_to_idx,
            measured_genes=obs_set,
            markers=ms_spec["markers"],
            name=ms_name,
            k_min=ms_spec.get("k_min"),
        )

    comp_scores: Dict[str, np.ndarray] = {}
    sp_measurable: Dict[str, bool] = {}
    precond_pass: Dict[str, np.ndarray] = {}

    for sp_name in siblings:
        sp_def = subpop_defs[sp_name]
        req_ms = list(sp_def.get("required_marker_sets", []))
        is_meas = all(marker_res[m].measurable for m in req_ms)
        sp_measurable[sp_name] = is_meas
        comp_ms = sp_def["competitive_marker_set"]
        comp_scores[sp_name] = marker_res[comp_ms].scores

        preds = list(sp_def.get("preconditions", []))
        if not preds:
            precond_pass[sp_name] = np.ones(n_cells, dtype=bool)
        elif not is_meas:
            precond_pass[sp_name] = np.zeros(n_cells, dtype=bool)
        else:
            p_vecs = [evaluate_predicate_spec(p, marker_res) for p in preds]
            precond_pass[sp_name] = kleene_all_vec(p_vecs, n_cells=n_cells) == int(KleeneTruth.TRUE)

    # Strict three-valued competitive sibling assignment:
    # If ANY sibling's competitive marker set is unmeasured (UNKNOWN/NaN), the competitive margin
    # `S_winner - max_{other != winner} S_other` is UNKNOWN so no cell may bypass the unmeasured sibling!
    all_comp_measurable = all(marker_res[subpop_defs[s]["competitive_marker_set"]].measurable for s in siblings)
    assigned = np.full(n_cells, "subpop_ambiguous", dtype=object)
    if all_comp_measurable and siblings:
        score_mat = np.vstack([comp_scores[s] for s in siblings])  # (K_sib, n_cells)
        best_i = np.argmax(score_mat, axis=0)
        best_v = score_mat[best_i, np.arange(n_cells)]
        if len(siblings) >= 2:
            masked = score_mat.copy()
            masked[best_i, np.arange(n_cells)] = -np.inf
            sec_v = np.max(masked, axis=0)
        else:
            sec_v = np.zeros(n_cells, dtype=np.float64)

        for ci in range(n_cells):
            winner = siblings[int(best_i[ci])]
            if (
                sp_measurable[winner]
                and best_v[ci] >= min_comp
                and (best_v[ci] - sec_v[ci]) >= sib_margin
                and precond_pass[winner][ci]
            ):
                assigned[ci] = winner

    eff_meas = {sp_name: bool(all_comp_measurable and sp_measurable[sp_name]) for sp_name in siblings}
    return assigned, eff_meas, siblings


def compute_three_valued_subpop_proportions(
    bag: BagExpressionInput,
    subpop_cfg: Mapping[str, Any],
    *,
    gate_axis_genes: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute strictly single-library three-valued subpopulation proportions inside a pure lineage bag."""
    assigned, eff_meas, siblings = assign_three_valued_subpop_labels(
        bag, subpop_cfg, gate_axis_genes=gate_axis_genes
    )
    if not siblings:
        return {}
    out_props: Dict[str, float] = {
        "subpop_ambiguous_frac": float(np.mean(assigned == "subpop_ambiguous")) if assigned.size > 0 else 1.0,
    }
    for sp_name in siblings:
        out_props[f"subpop_prop_{sp_name}"] = (
            float(np.mean(assigned == sp_name)) if (eff_meas.get(sp_name, False) and assigned.size > 0) else 0.0
        )
    return out_props


def build_shortcut_feature_tables_from_m1_m2(
    repo_root: Path,
    bags: Sequence[BagExpressionInput],
    *,
    stage: str = "M4_TIER2",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[str], List[str], List[Path]]:
    """Build strictly single-library `Composition-Only` and `Technical-Only` feature dicts for `bags`.

    Reads ONLY M1 `library_qc_summary.csv`, M2 `lineage_bags_index.parquet`, M2 per-library gate
    fates parquets, and static `configs/frozen_subpop_gates.yaml` via firewall.
    Returns `(comp_features_by_bag, tech_features_by_bag, comp_feature_names, tech_feature_names, accessed_paths)`.
    """
    root = repo_root.resolve()
    qc_path = root / "artifacts" / "m1" / "library_qc_summary.csv"
    m2_idx_path = root / "artifacts" / "m2" / "lineage_bags_index.parquet"
    subpop_cfg_path = root / "configs" / "frozen_subpop_gates.yaml"
    gate_axis_path = root / "configs" / "gate_axis_g_gate.txt"

    accessed: List[Path] = [qc_path, m2_idx_path, subpop_cfg_path, gate_axis_path]
    validate_path_access(qc_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    validate_path_access(m2_idx_path, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
    qc_df = pd.read_csv(qc_path).set_index("library_uid")
    m2_df = pd.read_parquet(m2_idx_path)
    subpop_cfg = load_frozen_subpop_config(root, stage=stage)
    with guarded_open(gate_axis_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        gate_axis_genes = [ln.strip() for ln in fh.read().decode("utf-8").splitlines() if ln.strip()]

    m2_lookup = {
        (str(r.library_uid), str(r.lineage)): r
        for r in m2_df.itertuples(index=False)
    }

    # Preload per-library M2 gate fate proportions once
    fate_props_by_lib: Dict[str, Dict[str, float]] = {}
    seen_paths: set[Path] = set(accessed)
    for lib_uid in sorted({b.library_uid for b in bags}):
        sub_rows = m2_df[m2_df["library_uid"] == lib_uid]
        if len(sub_rows) == 0:
            fate_props_by_lib[lib_uid] = {f: 0.0 for f in _CANONICAL_FATE_PROPS}
            continue
        fates_p = (root / str(sub_rows.iloc[0]["m2_gate_fates_rel_path"])).resolve()
        if fates_p not in seen_paths:
            validate_path_access(fates_p, stage=stage, mode="rb", repo_root=root, compute_sha256=True)
            seen_paths.add(fates_p)
            accessed.append(fates_p)
        fdf = pd.read_parquet(fates_p, columns=["final_fate"])
        n_tot = max(1, len(fdf))
        vc = fdf["final_fate"].value_counts().to_dict()
        fate_props_by_lib[lib_uid] = {
            f: float(vc.get(f, 0)) / float(n_tot) for f in _CANONICAL_FATE_PROPS
        }

    # Determine canonical subpop composition column names ONLY (zero binary measurability mask indicators!)
    lineages_present = sorted({b.lineage for b in bags})
    subpop_keys: List[str] = ["subpop_ambiguous_frac"]
    for lin in lineages_present:
        lin_cfg = subpop_cfg.get("lineages", {}).get(lin)
        if lin_cfg is not None:
            for sp_name in lin_cfg["sibling_competitive_subpops"]:
                k = f"subpop_prop_{sp_name}"
                if k not in subpop_keys:
                    subpop_keys.append(k)

    comp_names = (
        [f"fate_frac_{f}" for f in _CANONICAL_FATE_PROPS]
        + ["log1p_n_pure_bag", "log1p_n_cand_bag", "log1p_n_qc_pass_lib"]
        + subpop_keys
    )
    # Pure library/bag technical QC stats ONLY (zero continuous gene-expression pct_stress features!)
    tech_names = [
        "log1p_n_raw_barcodes",
        "log1p_n_qc_pass",
        "qc_pass_rate",
        "gate_axis_cov",
        "log1p_n_measured_genes",
        "median_n_genes_qc_pass",
        "bag_ambiguity_rate_u",
        "bag_u_is_nan",
        "bag_median_n_genes_detected",
        "bag_iqr_n_genes_detected",
    ]

    comp_by_bag: Dict[str, np.ndarray] = {}
    tech_by_bag: Dict[str, np.ndarray] = {}

    for bag in bags:
        lib_uid = bag.library_uid
        f_props = fate_props_by_lib.get(lib_uid, {f: 0.0 for f in _CANONICAL_FATE_PROPS})
        m2_row = m2_lookup.get((lib_uid, bag.lineage))
        n_pure = int(m2_row.n_pure_cells) if m2_row is not None else int(bag.n_cells)
        n_cand = int(m2_row.n_cand_pool) if m2_row is not None else int(bag.n_cells)
        n_qc_lib = int(m2_row.n_qc_pass) if m2_row is not None else int(bag.n_cells)
        u_val = float(m2_row.ambiguity_rate_u) if m2_row is not None else float("nan")

        sp_props = compute_three_valued_subpop_proportions(bag, subpop_cfg, gate_axis_genes=gate_axis_genes)
        c_vec = (
            [float(f_props[f]) for f in _CANONICAL_FATE_PROPS]
            + [math.log1p(max(0, n_pure)), math.log1p(max(0, n_cand)), math.log1p(max(0, n_qc_lib))]
            + [float(sp_props.get(k, 0.0)) for k in subpop_keys]
        )
        comp_by_bag[bag.bag_key] = np.asarray(c_vec, dtype=np.float64)

        # Bag-level detected genes technical stats strictly from single bag
        mat = bag.matrix.tocsr()
        n_det = np.diff(mat.indptr).astype(np.float64)
        med_det = float(np.median(n_det)) if n_det.size > 0 else 0.0
        iqr_det = float(np.percentile(n_det, 75) - np.percentile(n_det, 25)) if n_det.size > 0 else 0.0

        if lib_uid in qc_df.index:
            qrow = qc_df.loc[lib_uid]
            n_raw = float(qrow["n_raw_barcodes"])
            n_qc = float(qrow["n_qc_pass"])
            qc_rate = float(qrow["pct_qc_pass"]) / 100.0
            gate_cov = float(qrow["gate_axis_cov"])
            n_meas = float(qrow["n_measured_genes"])
            med_ng_qc = float(qrow["median_n_genes_qc_pass"]) if np.isfinite(qrow["median_n_genes_qc_pass"]) else med_det
        else:
            n_raw = float(bag.n_cells)
            n_qc = float(bag.n_cells)
            qc_rate = 1.0
            gate_cov = 1.0
            n_meas = float(len(bag.measured_genes))
            med_ng_qc = med_det

        u_is_nan = 1.0 if not np.isfinite(u_val) else 0.0
        u_clean = 0.0 if not np.isfinite(u_val) else float(u_val)
        t_vec = [
            math.log1p(max(0.0, n_raw)),
            math.log1p(max(0.0, n_qc)),
            qc_rate,
            gate_cov,
            math.log1p(max(0.0, n_meas)),
            med_ng_qc,
            u_clean,
            u_is_nan,
            med_det,
            iqr_det,
        ]
        tech_by_bag[bag.bag_key] = np.asarray(t_vec, dtype=np.float64)

    return comp_by_bag, tech_by_bag, comp_names, tech_names, accessed


def _fallback_bag_technical_vector(bag: BagExpressionInput) -> np.ndarray:
    """Self-contained single-bag technical QC vector when M1/M2 disk ledgers are not supplied (pure QC stats only)."""
    mat = bag.matrix.tocsr()
    n_det = np.diff(mat.indptr).astype(np.float64)
    med_det = float(np.median(n_det)) if n_det.size > 0 else 0.0
    iqr_det = float(np.percentile(n_det, 75) - np.percentile(n_det, 25)) if n_det.size > 0 else 0.0
    return np.asarray(
        [
            math.log1p(max(0, bag.n_cells)),
            math.log1p(max(0, len(bag.measured_genes))),
            med_det,
            iqr_det,
        ],
        dtype=np.float64,
    )


def _fallback_bag_composition_vector(bag: BagExpressionInput) -> np.ndarray:
    """Self-contained single-bag composition vector when M1/M2 disk ledgers are not supplied."""
    em = bag.extra_metadata
    return np.asarray(
        [
            math.log1p(max(0, bag.n_cells)),
            float(em.get("frac_pure_T_NK", 0.0)),
            float(em.get("frac_pure_Myeloid", 0.0)),
            float(em.get("frac_pure_B_Plasma", 0.0)),
            float(em.get("ambiguity_rate_u", 0.0)),
        ],
        dtype=np.float64,
    )


@dataclass
class _ConstantPriorClassifier:
    """Zero-variance fallback classifier (e.g. identical MissingMask across all training bags)."""

    constant_logit: float

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return np.full((x.shape[0],), self.constant_logit, dtype=np.float64)


@dataclass
class ShortcutFoldMember:
    fold_idx: int
    control_name: str
    c_val: float
    feature_names: Tuple[str, ...]
    mask_gene_subset: Optional[Tuple[str, ...]]  # Only for MissingMask-Only (varying genes in T_k)
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    estimator: Any
    n_params: int
    is_constant_fallback: bool

    def extract_vector(
        self,
        bag: BagExpressionInput,
        *,
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        if self.control_name == "MissingMask-Only":
            assert self.mask_gene_subset is not None
            if len(self.mask_gene_subset) == 0:
                return np.zeros((1,), dtype=np.float64)
            mg = bag.measured_genes
            return np.fromiter((1.0 if g in mg else 0.0 for g in self.mask_gene_subset), dtype=np.float64, count=len(self.mask_gene_subset))
        if precomputed_features is not None and bag.bag_key in precomputed_features:
            return np.asarray(precomputed_features[bag.bag_key], dtype=np.float64)
        if self.control_name == "Composition-Only":
            return _fallback_bag_composition_vector(bag)
        return _fallback_bag_technical_vector(bag)

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> float:
        x = self.extract_vector(bag, precomputed_features=precomputed_features)
        if self.is_constant_fallback:
            return float(self.estimator.decision_function(x.reshape(1, -1))[0])
        z = (x - self.scaler_mean) / self.scaler_std
        return float(np.asarray(self.estimator.decision_function(z.reshape(1, -1)), dtype=np.float64).ravel()[0])


@dataclass
class ShortcutControlPredictorT:
    """Frozen 5-member shortcut negative-control ensemble."""

    status: str
    control_name: str
    members: List[ShortcutFoldMember] = field(default_factory=list)
    best_c: float = 1.0
    platt: Optional[PlattCalibrator] = None
    tau_raw_0: float = 0.0
    tau_raw_sens75: float = float("nan")
    oof_achieved_sens75: float = float("nan")
    oof_predictions: List[Dict[str, Any]] = field(default_factory=list)
    dual_class_report: Dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0
    trainable_params_per_member: int = 0
    all_constant_mask_fallback: bool = False

    @property
    def is_evaluable(self) -> bool:
        return self.status == MODEL_STATUS_OK and len(self.members) == 5

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> BagPredictionResult:
        t0 = time.perf_counter()
        if not self.is_evaluable or self.platt is None:
            return BagPredictionResult(
                bag_key=bag.bag_key,
                cohort_id=bag.cohort_id,
                donor_uid=bag.donor_uid,
                tissue_type=bag.tissue_type,
                lesion_uid=bag.lesion_uid,
                library_uid=bag.library_uid,
                lineage=bag.lineage,
                is_abstained=True,
                abstain_reason=self.status,
                s_bar=float("nan"),
                p_T=float("nan"),
                y_hat_0=None,
                y_hat_sens75=None,
                member_raw_scores=None,
                cell_contributions=None,
                mean_attention_weights=None,
                gene_attributions=None,
                gene_weights=None,
                mean_beta0=None,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        member_scores = [mem.predict_bag(bag, precomputed_features=precomputed_features) for mem in self.members]
        member_probs = [float(self.platt.predict_proba(sc)) for sc in member_scores]
        s_bar = float(np.mean(member_scores))
        p_t = float(np.mean(member_probs))
        return BagPredictionResult(
            bag_key=bag.bag_key,
            cohort_id=bag.cohort_id,
            donor_uid=bag.donor_uid,
            tissue_type=bag.tissue_type,
            lesion_uid=bag.lesion_uid,
            library_uid=bag.library_uid,
            lineage=bag.lineage,
            is_abstained=False,
            abstain_reason=None,
            s_bar=s_bar,
            p_T=p_t,
            y_hat_0=1 if s_bar >= self.tau_raw_0 else 0,
            y_hat_sens75=1 if s_bar >= self.tau_raw_sens75 else 0,
            member_raw_scores=tuple(member_scores),
            cell_contributions=None,
            mean_attention_weights=None,
            gene_attributions=None,
            gene_weights=None,
            mean_beta0=None,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_bags(
        self,
        bags: Sequence[BagExpressionInput],
        *,
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> List[BagPredictionResult]:
        return [self.predict_bag(b, precomputed_features=precomputed_features) for b in bags]


def fit_shortcut_control(
    bags_T: Sequence[BagExpressionInput],
    *,
    control_name: str,
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    feature_names: Optional[Sequence[str]] = None,
    c_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> ShortcutControlPredictorT:
    """Fit one shortcut negative control strictly inside identical inner donor splits."""
    t_start = time.perf_counter()
    if control_name not in SHORTCUT_CONTROL_NAMES:
        raise ValueError(f"Unknown control_name={control_name!r}; expected one of {SHORTCUT_CONTROL_NAMES}")

    eligible_bags = sorted(
        [b for b in bags_T if b.is_eligible],
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )
    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return ShortcutControlPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            control_name=control_name,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return ShortcutControlPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            control_name=control_name,
            dual_class_report=dual_report,
            fit_seconds=time.perf_counter() - t_start,
        )

    prepared: List[Dict[str, Any]] = []
    for k, (tr_donors, va_donors) in enumerate(resolved_inner):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_tum_bags = [b for b in eligible_bags if b.donor_uid in tr_set and b.tissue_type in {"PT", "LM"}]
        va_bags = [b for b in eligible_bags if b.donor_uid in va_set]
        tr_metas = [_bag_meta(b) for b in tr_tum_bags]
        y_tr = np.asarray([1 if m.tissue_type == "LM" else 0 for m in tr_metas], dtype=np.int64)
        w_tr = compute_lesion_weights(tr_metas)

        mask_genes: Optional[Tuple[str, ...]] = None
        fnames: Tuple[str, ...]
        if control_name == "MissingMask-Only":
            # Strictly binary m_g(b) over genes that vary across T_k tumor bags (NEVER looks at V_k!)
            union_genes = sorted(set().union(*(b.measured_genes for b in tr_tum_bags)))
            varying: List[str] = []
            for g in union_genes:
                present_cnt = sum(1 for b in tr_tum_bags if g in b.measured_genes)
                if 0 < present_cnt < len(tr_tum_bags):
                    varying.append(g)
            # Cap extremely high-dim redundant mask columns deterministically by variance then gene name
            if len(varying) > 2048:
                scores_v = []
                for g in varying:
                    p = sum(1 for b in tr_tum_bags if g in b.measured_genes) / float(len(tr_tum_bags))
                    scores_v.append((-p * (1.0 - p), g))
                scores_v.sort()
                varying = [g for _, g in scores_v[:2048]]
            mask_genes = tuple(varying)
            fnames = mask_genes
            if len(mask_genes) > 0:
                x_tr_raw = np.vstack(
                    [
                        np.fromiter((1.0 if g in b.measured_genes else 0.0 for g in mask_genes), dtype=np.float64, count=len(mask_genes))
                        for b in tr_tum_bags
                    ]
                )
                x_va_map = {
                    b.bag_key: np.fromiter((1.0 if g in b.measured_genes else 0.0 for g in mask_genes), dtype=np.float64, count=len(mask_genes))
                    for b in va_bags
                }
            else:
                x_tr_raw = np.zeros((len(tr_tum_bags), 1), dtype=np.float64)
                x_va_map = {b.bag_key: np.zeros((1,), dtype=np.float64) for b in va_bags}
        else:
            def _vec(bag: BagExpressionInput) -> np.ndarray:
                if precomputed_features is not None and bag.bag_key in precomputed_features:
                    return np.asarray(precomputed_features[bag.bag_key], dtype=np.float64)
                if control_name == "Composition-Only":
                    return _fallback_bag_composition_vector(bag)
                return _fallback_bag_technical_vector(bag)

            x_tr_raw = np.vstack([_vec(b) for b in tr_tum_bags]).astype(np.float64, copy=False)
            x_va_map = {b.bag_key: _vec(b) for b in va_bags}
            fnames = (
                tuple(feature_names)
                if feature_names is not None and len(feature_names) == x_tr_raw.shape[1]
                else tuple(f"f{i}" for i in range(x_tr_raw.shape[1]))
            )

        mu = np.mean(x_tr_raw, axis=0)
        sd_raw = np.std(x_tr_raw, axis=0, ddof=0)
        is_const = bool(np.all(sd_raw <= 1e-12))
        sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
        x_tr_z = (x_tr_raw - mu) / sd

        prepared.append(
            {
                "fold_idx": k,
                "train_donors": tuple(tr_donors),
                "feature_names": fnames,
                "mask_genes": mask_genes,
                "mu": mu,
                "sd": sd,
                "is_const": is_const,
                "x_tr_z": x_tr_z,
                "y_tr": y_tr,
                "w_tr": w_tr,
                "val_bags": va_bags,
                "x_va_map": x_va_map,
            }
        )

    members_by_c: Dict[float, List[ShortcutFoldMember]] = {float(c): [] for c in c_grid}
    oof_metas_by_c: Dict[float, List[BagMeta]] = {float(c): [] for c in c_grid}
    oof_scores_by_c: Dict[float, List[float]] = {float(c): [] for c in c_grid}
    oof_folds_by_c: Dict[float, List[int]] = {float(c): [] for c in c_grid}

    for pf in prepared:
        k = int(pf["fold_idx"])
        donors_sha = hashlib.sha256(",".join(pf["train_donors"]).encode("utf-8")).hexdigest()[:16]
        w_sum = float(np.sum(pf["w_tr"]))
        w_norm = pf["w_tr"] / w_sum if w_sum > 0.0 else np.ones(len(pf["y_tr"]), dtype=np.float64) / len(pf["y_tr"])
        y_bar = float(np.clip(np.sum(w_norm * pf["y_tr"]), 1e-6, 1.0 - 1e-6))
        const_logit = float(math.log(y_bar / (1.0 - y_bar)))

        for c_val in c_grid:
            cf = float(c_val)
            if pf["is_const"]:
                est: Any = _ConstantPriorClassifier(constant_logit=const_logit)
                n_params = 1
            else:
                seed = derive_seed32("sklearn_logreg", "shortcut", control_name, k, cf, donors_sha)
                est = build_l2_logreg(c_val=cf, random_state=seed, max_iter=2000)
                est.fit(pf["x_tr_z"], pf["y_tr"], sample_weight=w_norm)
                n_params = int(pf["x_tr_z"].shape[1] + 1)

            mem = ShortcutFoldMember(
                fold_idx=k,
                control_name=control_name,
                c_val=cf,
                feature_names=pf["feature_names"],
                mask_gene_subset=pf["mask_genes"],
                scaler_mean=pf["mu"],
                scaler_std=pf["sd"],
                estimator=est,
                n_params=n_params,
                is_constant_fallback=bool(pf["is_const"]),
            )
            members_by_c[cf].append(mem)

            for vbag in pf["val_bags"]:
                vx = pf["x_va_map"][vbag.bag_key]
                if pf["is_const"]:
                    sc = float(est.decision_function(vx.reshape(1, -1))[0])
                else:
                    vz = (vx - pf["mu"]) / pf["sd"]
                    sc = float(np.asarray(est.decision_function(vz.reshape(1, -1)), dtype=np.float64).ravel()[0])
                oof_metas_by_c[cf].append(_bag_meta(vbag))
                oof_scores_by_c[cf].append(sc)
                oof_folds_by_c[cf].append(k)

    # Select C strictly from inner OOF weighted tumor BCE with Sens>=0.50 feasibility & smaller-C tie-break
    cand_evals: List[Tuple[float, float, float]] = []
    for c_val in c_grid:
        cf = float(c_val)
        metas = oof_metas_by_c[cf]
        if not metas:
            continue
        scores = np.asarray(oof_scores_by_c[cf], dtype=np.float64)
        w = compute_lesion_weights(metas)
        tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in metas], dtype=bool)
        if not np.any(tum_m) or float(np.sum(w[tum_m])) <= 0.0:
            continue
        y_t = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in metas], dtype=np.float64)[tum_m]
        s_t = scores[tum_m]
        lm_m = y_t >= 0.5
        pt_m = y_t < 0.5
        if not (np.any(lm_m) and np.any(pt_m)):
            continue
        w_t = w[tum_m] / float(np.sum(w[tum_m]))
        w_lm_sum = float(np.sum(w_t[lm_m]))
        if w_lm_sum <= 0.0:
            continue
        bce = float(np.sum(w_t * (np.logaddexp(0.0, np.clip(s_t, -40.0, 40.0)) - y_t * np.clip(s_t, -40.0, 40.0))))
        sens_lm = float(np.sum(w_t[lm_m] * (s_t[lm_m] >= 0.0)) / w_lm_sum)
        cand_evals.append((cf, bce, sens_lm))

    if not cand_evals:
        return ShortcutControlPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            control_name=control_name,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    feasible = [x for x in cand_evals if x[2] >= SENS_FEASIBILITY_MIN - 1e-12]
    if not feasible:
        max_s = max(x[2] for x in cand_evals)
        feasible = [x for x in cand_evals if x[2] >= max_s - 1e-12]
    min_bce = min(x[1] for x in feasible)
    tied = [x for x in feasible if x[1] <= min_bce + GAMMA_TIE_TOL]
    best_c = min(tied, key=lambda x: x[0])[0]

    best_members = members_by_c[best_c]
    best_metas = oof_metas_by_c[best_c]
    best_scores = np.asarray(oof_scores_by_c[best_c], dtype=np.float64)
    best_folds = oof_folds_by_c[best_c]

    all_w = compute_lesion_weights(best_metas)
    tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in best_metas], dtype=bool)
    tum_scores = best_scores[tum_m]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in best_metas], dtype=np.float64)[tum_m]
    tum_w = all_w[tum_m]

    platt = fit_regularized_platt(tum_scores, tum_y, tum_w)
    tau_s75, ach_s75 = compute_oof_matched_sensitivity_threshold(
        tum_scores, tum_y, tum_w, target_sens=TARGET_MATCHED_SENS
    )

    oof_rows = [
        {
            "bag_key": meta.bag_key,
            "cohort_id": meta.cohort_id,
            "donor_uid": meta.donor_uid,
            "tissue_type": meta.tissue_type,
            "lesion_uid": meta.lesion_uid,
            "library_uid": meta.library_uid,
            "lineage": meta.lineage,
            "inner_val_fold": int(fk),
            "oof_raw_score": float(sc),
            "oof_prob": float(platt.predict_proba(float(sc))),
            "y_hat_0": 1 if float(sc) >= 0.0 else 0,
            "y_hat_sens75": 1 if float(sc) >= tau_s75 else 0,
            "lesion_weight": float(wb),
        }
        for meta, sc, fk, wb in zip(best_metas, best_scores, best_folds, all_w)
    ]

    return ShortcutControlPredictorT(
        status=MODEL_STATUS_OK,
        control_name=control_name,
        members=best_members,
        best_c=best_c,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_s75,
        oof_achieved_sens75=ach_s75,
        oof_predictions=oof_rows,
        dual_class_report=dual_report,
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=int(round(float(np.mean([m.n_params for m in best_members])))),
        all_constant_mask_fallback=all(m.is_constant_fallback for m in best_members),
    )

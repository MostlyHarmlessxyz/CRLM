"""scPanel (Briefings in Bioinformatics 2024) sparse gene-panel wrapper with 100% inner-fold encapsulation.

Implements V2.7 Master Specification §1.3 item 6 & Part 04 §1:
- Univariate screening, standardization, SVM-RFE panel-size `k` selection, cell-level SVM fitting,
  and patient-level aggregation are 100% encapsulated strictly inside each inner training fold
  `T_k = T \\ V_k` (ZERO access to `V_k` or outer test bags during gene selection or scaling!).
- Uses exact Task A hierarchical tumor lesion weights, `derive_seed32("sklearn_linsvc", ...)` and
  `make_numpy_rng("scpanel_sub", ...)`, inner-OOF Platt calibration `(a_T, c_T)`, and dual frozen
  working points (`tau_raw_0 = 0.0` and `tau_raw_sens75`).
- Exports an explicit Panel Stability Jaccard Ledger (`compute_panel_jaccard_summary`) quantifying
  biomarker panel reproducibility across inner and outer folds!
"""

from __future__ import annotations

import hashlib
import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.svm import LinearSVC

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    compute_inner_fold_train_axis,
    normalize_bag_on_gene_axis,
)
from crlm_v2.infra.determinism import derive_seed32, make_numpy_rng
from crlm_v2.models.fit_operator import (
    BagMeta,
    BagPredictionResult,
    MODEL_STATUS_DEGENERATE,
    MODEL_STATUS_OK,
    PlattCalibrator,
    TARGET_MATCHED_SENS,
    _bag_meta,
    _build_inner_splits_for_T,
    _check_dual_class_gate,
    compute_lesion_weights,
    compute_oof_matched_sensitivity_threshold,
    fit_regularized_platt,
)


ABSTAIN_SCPANEL_MISSING_PANEL_GENES = "ABSTAIN_SCPANEL_MISSING_PANEL_GENES"
DEFAULT_SCPANEL_SCREEN_TOP: int = 200
DEFAULT_SCPANEL_K_CANDIDATES: Tuple[int, ...] = (10, 20, 30, 50, 75, 100)
DEFAULT_SCPANEL_MIN_COVERAGE: float = 0.95
DEFAULT_MAX_CELLS_PER_BAG_TRAIN: int = 200


def compute_panel_jaccard_summary(panels: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Compute pairwise Jaccard stability statistics and gene frequency counts across fold panels."""
    sets = [frozenset(str(g) for g in p) for p in panels]
    n = len(sets)
    if n < 2:
        return {
            "n_panels": n,
            "n_pairs": 0,
            "mean_jaccard": float("nan"),
            "min_jaccard": float("nan"),
            "max_jaccard": float("nan"),
            "mean_panel_size": float(np.mean([len(s) for s in sets])) if sets else 0.0,
            "gene_frequencies": {g: 1 for g in sorted(sets[0])} if sets else {},
        }

    j_vals: List[float] = []
    for a, b in itertools.combinations(range(n), 2):
        union_sz = len(sets[a] | sets[b])
        inter_sz = len(sets[a] & sets[b])
        j_vals.append(float(inter_sz) / float(union_sz) if union_sz > 0 else 1.0)

    freq: Dict[str, int] = {}
    for s in sets:
        for g in s:
            freq[g] = freq.get(g, 0) + 1
    freq_sorted = dict(sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])))

    return {
        "n_panels": n,
        "n_pairs": len(j_vals),
        "mean_jaccard": float(np.mean(j_vals)),
        "min_jaccard": float(np.min(j_vals)),
        "max_jaccard": float(np.max(j_vals)),
        "mean_panel_size": float(np.mean([len(s) for s in sets])),
        "gene_frequencies": freq_sorted,
    }


def _weighted_univariate_welch_t(
    x_bag: np.ndarray,  # (n_bags, n_genes)
    y: np.ndarray,  # (n_bags,) in {0, 1}
    w: np.ndarray,  # (n_bags,) non-negative
) -> np.ndarray:
    """Compute donor-lesion weighted Welch t-statistic per gene strictly on T_k tumor bags."""
    pos = y == 1
    neg = y == 0
    w_pos = w[pos]
    w_neg = w[neg]
    w_pos = w_pos / max(float(np.sum(w_pos)), 1e-12)
    w_neg = w_neg / max(float(np.sum(w_neg)), 1e-12)

    mu_pos = w_pos @ x_bag[pos]
    mu_neg = w_neg @ x_bag[neg]
    var_pos = w_pos @ ((x_bag[pos] - mu_pos) ** 2)
    var_neg = w_neg @ ((x_bag[neg] - mu_neg) ** 2)

    n_pos = max(1.0, float(np.sum(pos)))
    n_neg = max(1.0, float(np.sum(neg)))
    se = np.sqrt(var_pos / n_pos + var_neg / n_neg + 1e-6)
    return (mu_pos - mu_neg) / se


def _svm_rfe_ranking(
    x_z: np.ndarray,  # (n_bags, m_screen)
    y: np.ndarray,
    w_scaled: np.ndarray,
    *,
    gene_names: Sequence[str],
    seed_tokens: Sequence[object],
) -> List[int]:
    """Deterministic backward SVM-RFE returning feature indices sorted from MOST to LEAST important."""
    n_feat = x_z.shape[1]
    remaining = list(range(n_feat))
    eliminated_order: List[int] = []  # least important first

    step = 0
    while len(remaining) > 1:
        seed = derive_seed32("sklearn_linsvc", "scpanel_rfe", step, *seed_tokens)
        clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=seed)
        clf.fit(x_z[:, remaining], y, sample_weight=w_scaled)
        abs_w = np.abs(np.asarray(clf.coef_, dtype=np.float64).ravel())

        # Eliminate ~20% of remaining features per round while >= 40, then 5 at a time, then 1 at a time
        n_rem = len(remaining)
        if n_rem > 60:
            n_drop = max(1, n_rem // 5)
        elif n_rem > 20:
            n_drop = min(5, n_rem - 20)
        else:
            n_drop = 1

        # Deterministic sort: smallest |w_g|, tie-break lexicographically descending gene name so earlier name stays
        order = sorted(range(n_rem), key=lambda idx: (float(abs_w[idx]), gene_names[remaining[idx]]))
        drop_local = set(order[:n_drop])
        for loc in order[:n_drop]:
            eliminated_order.append(remaining[loc])
        remaining = [remaining[i] for i in range(n_rem) if i not in drop_local]
        step += 1

    if remaining:
        eliminated_order.append(remaining[0])
    # Reverse so rank 0 is most important
    return list(reversed(eliminated_order))


def _screen_standardize_and_rfe_rank(
    x_bag: np.ndarray,  # (n_bags, n_axis)
    y: np.ndarray,  # (n_bags,)
    w: np.ndarray,  # (n_bags,) Task A weights
    *,
    axis_genes: Sequence[str],
    n_screen: int,
    seed_tokens: Sequence[object],
) -> Tuple[np.ndarray, np.ndarray]:
    """Run univariate screening, standardization, and SVM-RFE STRICTLY on the supplied training bags."""
    n_axis = len(axis_genes)
    t_stats = _weighted_univariate_welch_t(x_bag, y, w)
    m_scr = min(int(n_screen), n_axis)
    order_scr = sorted(range(n_axis), key=lambda idx: (-abs(float(t_stats[idx])), axis_genes[idx]))
    scr_cols = np.asarray(order_scr[:m_scr], dtype=np.int64)
    scr_genes = [axis_genes[int(i)] for i in scr_cols]

    x_scr = x_bag[:, scr_cols]
    mu_bag = np.mean(x_scr, axis=0)
    sd_bag = np.std(x_scr, axis=0, ddof=0)
    sd_bag = np.where(sd_bag > 1e-8, sd_bag, 1.0)
    x_scr_z = (x_scr - mu_bag) / sd_bag

    w_sum = float(np.sum(w))
    w_norm = (w / w_sum) if w_sum > 0.0 else np.full(len(y), 1.0 / float(max(1, len(y))), dtype=np.float64)
    ranked_local = _svm_rfe_ranking(
        x_scr_z, y, w_norm, gene_names=scr_genes, seed_tokens=seed_tokens
    )
    ranked_axis_cols = scr_cols[np.asarray(ranked_local, dtype=np.int64)]
    return scr_cols, ranked_axis_cols


def _fit_cell_level_svm_on_panel(
    tr_bags: Sequence[BagExpressionInput],
    tr_norm_mats: Sequence[Any],
    tr_metas: Sequence[BagMeta],
    tr_w: np.ndarray,
    panel_axis_cols: np.ndarray,
    *,
    max_cells_per_bag_train: int,
    fold_idx: int,
    axis_sha: str,
    seed_tokens: Sequence[object],
    c_val: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit deployed-identical cell-level LinearSVC strictly on supplied training bags & panel columns."""
    cell_blocks: List[np.ndarray] = []
    cell_y_list: List[np.ndarray] = []
    cell_w_list: List[np.ndarray] = []
    for bag, x_log, m_b, w_b in zip(tr_bags, tr_norm_mats, tr_metas, tr_w):
        n_c = int(x_log.shape[0])
        if n_c > max_cells_per_bag_train:
            rng = make_numpy_rng("scpanel_sub", fold_idx, axis_sha[:16], bag.bag_key)
            pick = np.sort(rng.choice(n_c, size=int(max_cells_per_bag_train), replace=False))
            sub_c = x_log[pick, :][:, panel_axis_cols].toarray().astype(np.float64, copy=False)
        else:
            sub_c = x_log[:, panel_axis_cols].toarray().astype(np.float64, copy=False)
        n_sub = int(sub_c.shape[0])
        y_val = 1 if m_b.tissue_type == "LM" else 0
        cell_blocks.append(sub_c)
        cell_y_list.append(np.full((n_sub,), y_val, dtype=np.int64))
        cell_w_list.append(np.full((n_sub,), float(w_b) / float(max(1, n_sub)), dtype=np.float64))

    x_cell_tr = np.vstack(cell_blocks)
    y_cell_tr = np.concatenate(cell_y_list)
    w_cell_tr = np.concatenate(cell_w_list)
    w_sum = float(np.sum(w_cell_tr))
    w_cell_norm = (
        (w_cell_tr / w_sum)
        if w_sum > 0.0
        else np.full(len(y_cell_tr), 1.0 / float(max(1, len(y_cell_tr))), dtype=np.float64)
    )

    mu_cell = np.mean(x_cell_tr, axis=0)
    sd_cell_raw = np.std(x_cell_tr, axis=0, ddof=0)
    sd_cell = np.where(sd_cell_raw > 1e-8, sd_cell_raw, 1.0)
    x_cell_z = (x_cell_tr - mu_cell) / sd_cell

    clf_seed = derive_seed32("sklearn_linsvc", "scpanel_cell", *seed_tokens)
    clf = LinearSVC(C=float(c_val), dual="auto", max_iter=5000, random_state=clf_seed)
    clf.fit(x_cell_z, y_cell_tr, sample_weight=w_cell_norm)

    coef_vec = np.asarray(clf.coef_, dtype=np.float64).ravel()
    intercept_val = float(np.asarray(clf.intercept_, dtype=np.float64).ravel()[0])
    return mu_cell, sd_cell, coef_vec, intercept_val


def _score_raw_bags_with_cell_svm(
    va_bags: Sequence[BagExpressionInput],
    sub_axis_genes: Tuple[str, ...],
    panel_genes: Tuple[str, ...],
    mu_cell: np.ndarray,
    sd_cell: np.ndarray,
    coef_vec: np.ndarray,
    intercept_val: float,
    min_panel_coverage: float,
) -> List[Optional[float]]:
    """Score nested validation bags strictly on `sub_axis_genes` matching deployed `ScPanelFoldMember.predict_bag`."""
    out_scores: List[Optional[float]] = []
    k_sz = len(panel_genes)
    for bag in va_bags:
        avail = bag.measured_genes & frozenset(str(g) for g in bag.genes)
        obs_panel = [g for g in panel_genes if g in avail]
        cov = float(len(obs_panel)) / float(max(1, k_sz))
        if cov < min_panel_coverage or len(obs_panel) == 0:
            out_scores.append(None)
            continue
        x_log, obs_axis, _ = normalize_bag_on_gene_axis(bag, sub_axis_genes, scale_factor=10000.0)
        axis_map = {g: i for i, g in enumerate(obs_axis)}
        z_mat = np.zeros((bag.n_cells, k_sz), dtype=np.float64)
        obs_panel_pos: List[int] = []
        obs_axis_cols: List[int] = []
        for p_idx, g in enumerate(panel_genes):
            if g in axis_map:
                obs_panel_pos.append(p_idx)
                obs_axis_cols.append(axis_map[g])
        if obs_axis_cols:
            sub = x_log[:, obs_axis_cols].toarray().astype(np.float64, copy=False)
            pos_arr = np.asarray(obs_panel_pos, dtype=np.int64)
            z_mat[:, pos_arr] = (sub - mu_cell[pos_arr]) / sd_cell[pos_arr]
        out_scores.append(float(np.mean(z_mat @ coef_vec + intercept_val)))
    return out_scores


def _nested_select_panel_k_strictly_inside_Tk(
    *,
    tr_all_bags: Sequence[BagExpressionInput],
    tr_tum_bags: Sequence[BagExpressionInput],
    tr_metas: Sequence[BagMeta],
    y_tr: np.ndarray,
    fold_idx: int,
    n_screen: int,
    k_candidates: Sequence[int],
    min_panel_coverage: float,
    max_cells_per_bag_train: int,
    seed_tokens: Sequence[object],
) -> int:
    """Choose optimal panel size k* strictly inside T_k via 100% leak-free donor-grouped 3-fold nested CV.

    The nested gene axis `G_tr(tr_sub)`, CP10k normalization, univariate screening, standardization,
    SVM-RFE ranking, AND deployed-identical cell-level LinearSVC are ALL fit exclusively from `tr_sub`
    ONLY (ZERO `va_sub` header, denominator, feature, or label leakage!).
    """
    valid_ks = sorted({int(k) for k in k_candidates if int(k) >= 1})
    if len(valid_ks) == 1:
        return valid_ks[0]

    donors = [m.donor_uid for m in tr_metas]
    unique_donors = sorted(set(donors))
    n_nested = min(3, len(unique_donors))
    if n_nested < 2:
        return valid_ks[0]

    # Deterministic round-robin donor assignment to nested folds inside T_k
    donor_to_nf = {d: (i % n_nested) for i, d in enumerate(unique_donors)}
    bag_nf = np.asarray([donor_to_nf[d] for d in donors], dtype=np.int64)

    oof_s_by_k: Dict[int, List[float]] = {k_c: [] for k_c in valid_ks}
    oof_y_by_k: Dict[int, List[float]] = {k_c: [] for k_c in valid_ks}
    oof_m_by_k: Dict[int, List[BagMeta]] = {k_c: [] for k_c in valid_ks}

    for nf in range(n_nested):
        tr_idx = [i for i in range(len(tr_tum_bags)) if int(bag_nf[i]) != nf]
        va_idx = [i for i in range(len(tr_tum_bags)) if int(bag_nf[i]) == nf]
        if not va_idx or len(np.unique(y_tr[tr_idx])) < 2:
            continue

        tr_sub_tum_bags = [tr_tum_bags[i] for i in tr_idx]
        va_sub_tum_bags = [tr_tum_bags[i] for i in va_idx]
        tr_sub_donors = {b.donor_uid for b in tr_sub_tum_bags}
        # Include ONLY nested-training donor bags when constructing nested G_tr(tr_sub)!
        tr_sub_all_bags = [b for b in tr_all_bags if b.donor_uid in tr_sub_donors]
        sub_axis_genes, sub_axis_sha = compute_inner_fold_train_axis(tr_sub_all_bags)
        n_sub_axis = len(sub_axis_genes)
        if n_sub_axis == 0:
            continue

        tr_sub_mats = []
        sub_bag_means: List[np.ndarray] = []
        for bag in tr_sub_tum_bags:
            x_log, obs_g, _ = normalize_bag_on_gene_axis(bag, sub_axis_genes, scale_factor=10000.0)
            if len(obs_g) != n_sub_axis:
                raise RuntimeError(f"Nested train bag {bag.bag_key} missing genes from its own G_tr(tr_sub)")
            tr_sub_mats.append(x_log)
            sub_bag_means.append(np.asarray(x_log.mean(axis=0), dtype=np.float64).ravel())
        x_bag_sub = np.vstack(sub_bag_means)

        tr_sub_metas = [tr_metas[i] for i in tr_idx]
        y_sub = y_tr[tr_idx]
        w_sub = compute_lesion_weights(tr_sub_metas)

        # Screening + standardization + SVM-RFE STRICTLY on nested tr_sub ONLY!
        _, ranked_axis_sub = _screen_standardize_and_rfe_rank(
            x_bag_sub,
            y_sub,
            w_sub,
            axis_genes=sub_axis_genes,
            n_screen=n_screen,
            seed_tokens=("nested", nf, sub_axis_sha[:16], *seed_tokens),
        )

        va_sub_metas = [tr_metas[i] for i in va_idx]
        va_sub_y = y_tr[va_idx].astype(np.float64)

        for k_cand in valid_ks:
            panel_cols = ranked_axis_sub[: min(k_cand, len(ranked_axis_sub))]
            panel_genes = tuple(sub_axis_genes[int(c)] for c in panel_cols)
            mu_c, sd_c, coef_c, int_c = _fit_cell_level_svm_on_panel(
                tr_sub_tum_bags,
                tr_sub_mats,
                tr_sub_metas,
                w_sub,
                panel_cols,
                max_cells_per_bag_train=max_cells_per_bag_train,
                fold_idx=fold_idx,
                axis_sha=sub_axis_sha,
                seed_tokens=("nested_k", k_cand, nf, sub_axis_sha[:16], *seed_tokens),
            )
            va_scores = _score_raw_bags_with_cell_svm(
                va_sub_tum_bags,
                sub_axis_genes,
                panel_genes,
                mu_c,
                sd_c,
                coef_c,
                int_c,
                min_panel_coverage=min_panel_coverage,
            )
            for sc_v, y_v, m_v in zip(va_scores, va_sub_y.tolist(), va_sub_metas):
                if sc_v is not None:
                    oof_s_by_k[k_cand].append(float(sc_v))
                    oof_y_by_k[k_cand].append(float(y_v))
                    oof_m_by_k[k_cand].append(m_v)

    best_k = valid_ks[0]
    best_bce = float("inf")
    for k_cand in valid_ks:
        if not oof_s_by_k[k_cand]:
            continue
        s_arr = np.clip(np.asarray(oof_s_by_k[k_cand], dtype=np.float64), -30.0, 30.0)
        y_arr = np.asarray(oof_y_by_k[k_cand], dtype=np.float64)
        w_arr = compute_lesion_weights(oof_m_by_k[k_cand])
        w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
        bce = float(np.sum(w_arr * (np.logaddexp(0.0, s_arr) - y_arr * s_arr)))
        # Prefer smaller k on ties within 1e-6 (parsimonious biomarker panel)
        if bce < best_bce - 1e-6:
            best_bce = bce
            best_k = k_cand

    return int(best_k)


@dataclass
class ScPanelFoldMember:
    """One inner-fold scPanel member: frozen gene panel, scaler, and cell-level LinearSVC strictly from T_k."""

    fold_idx: int
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    selected_panel_genes: Tuple[str, ...]
    panel_cell_mean: np.ndarray  # (k*,) float64
    panel_cell_std: np.ndarray  # (k*,) float64
    coef: np.ndarray  # (k*,) float64
    intercept: float
    min_panel_coverage: float
    n_params: int
    train_donors: Tuple[str, ...] = ()

    def predict_bag(self, bag: BagExpressionInput) -> Dict[str, Any]:
        avail = bag.measured_genes & frozenset(str(g) for g in bag.genes)
        obs_panel = [g for g in self.selected_panel_genes if g in avail]
        cov = float(len(obs_panel)) / float(max(1, len(self.selected_panel_genes)))
        if cov < self.min_panel_coverage or len(obs_panel) == 0:
            return {
                "gate_passed": False,
                "abstain_reason": ABSTAIN_SCPANEL_MISSING_PANEL_GENES,
                "panel_coverage": cov,
            }

        x_log, obs_axis, _ = normalize_bag_on_gene_axis(bag, self.train_axis_genes, scale_factor=10000.0)
        axis_map = {g: i for i, g in enumerate(obs_axis)}

        # Extract standardized panel matrix (missing panel genes within tolerance stay 0-centered)
        n_cells = bag.n_cells
        k_sz = len(self.selected_panel_genes)
        z_mat = np.zeros((n_cells, k_sz), dtype=np.float64)
        obs_panel_pos: List[int] = []
        obs_axis_cols: List[int] = []
        for p_idx, g in enumerate(self.selected_panel_genes):
            if g in axis_map:
                obs_panel_pos.append(p_idx)
                obs_axis_cols.append(axis_map[g])

        if obs_axis_cols:
            sub = x_log[:, obs_axis_cols].toarray().astype(np.float64, copy=False)
            pos_arr = np.asarray(obs_panel_pos, dtype=np.int64)
            z_mat[:, pos_arr] = (sub - self.panel_cell_mean[pos_arr]) / self.panel_cell_std[pos_arr]

        # Cell-level linear SVM margins -> patient-lesion mean aggregation
        cell_scores = z_mat @ self.coef + self.intercept  # (n_cells,)
        bag_score = float(np.mean(cell_scores))
        inv_n = 1.0 / float(max(1, n_cells))
        cell_contrib = (inv_n * (z_mat @ self.coef)).astype(np.float32)
        gene_attr = {
            g: float(self.coef[i] * float(np.mean(z_mat[:, i])))
            for i, g in enumerate(self.selected_panel_genes)
        }
        return {
            "gate_passed": True,
            "abstain_reason": None,
            "raw_score": bag_score,
            "beta0": float(self.intercept),
            "panel_coverage": cov,
            "cell_contributions": cell_contrib,
            "attention_weights": np.full((n_cells,), inv_n, dtype=np.float32),
            "gene_attributions": gene_attr,
            "gene_weights": {g: float(w) for g, w in zip(self.selected_panel_genes, self.coef)},
        }


@dataclass
class ScPanelPredictorT:
    """Frozen 5-member scPanel ensemble with built-in panel stability Jaccard ledger."""

    status: str
    model_name: str = "scPanel"
    representation: str = "GeneExpr"
    members: List[ScPanelFoldMember] = field(default_factory=list)
    platt: Optional[PlattCalibrator] = None
    tau_raw_0: float = 0.0
    tau_raw_sens75: float = float("nan")
    oof_achieved_sens75: float = float("nan")
    oof_predictions: List[Dict[str, Any]] = field(default_factory=list)
    panel_stability: Dict[str, Any] = field(default_factory=dict)
    dual_class_report: Dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0
    trainable_params_per_member: int = 0

    @property
    def is_evaluable(self) -> bool:
        return self.status == MODEL_STATUS_OK and len(self.members) == 5

    @property
    def member_panels(self) -> List[Tuple[str, ...]]:
        return [m.selected_panel_genes for m in self.members]

    def predict_bag(self, bag: BagExpressionInput) -> BagPredictionResult:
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

        member_scores: List[float] = []
        member_probs: List[float] = []
        contrib_sum: Optional[np.ndarray] = None
        attn_sum: Optional[np.ndarray] = None
        gene_attr_acc: Dict[str, float] = {}
        gene_w_acc: Dict[str, float] = {}
        beta0s: List[float] = []
        n_m = float(len(self.members))

        for mem in self.members:
            res = mem.predict_bag(bag)
            if not res["gate_passed"]:
                return BagPredictionResult(
                    bag_key=bag.bag_key,
                    cohort_id=bag.cohort_id,
                    donor_uid=bag.donor_uid,
                    tissue_type=bag.tissue_type,
                    lesion_uid=bag.lesion_uid,
                    library_uid=bag.library_uid,
                    lineage=bag.lineage,
                    is_abstained=True,
                    abstain_reason=str(res["abstain_reason"]),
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
            sc = float(res["raw_score"])
            member_scores.append(sc)
            member_probs.append(float(self.platt.predict_proba(sc)))
            beta0s.append(float(res["beta0"]))
            c_k = res["cell_contributions"].astype(np.float64)
            a_k = res["attention_weights"].astype(np.float64)
            contrib_sum = c_k if contrib_sum is None else (contrib_sum + c_k)
            attn_sum = a_k if attn_sum is None else (attn_sum + a_k)
            for g, v in res["gene_attributions"].items():
                gene_attr_acc[g] = gene_attr_acc.get(g, 0.0) + float(v) / n_m
            for g, v in res["gene_weights"].items():
                gene_w_acc[g] = gene_w_acc.get(g, 0.0) + float(v) / n_m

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
            cell_contributions=(contrib_sum / n_m).astype(np.float32) if contrib_sum is not None else None,
            mean_attention_weights=(attn_sum / n_m).astype(np.float32) if attn_sum is not None else None,
            gene_attributions=gene_attr_acc,
            gene_weights=gene_w_acc,
            mean_beta0=float(np.mean(beta0s)) if beta0s else None,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_bags(self, bags: Sequence[BagExpressionInput]) -> List[BagPredictionResult]:
        return [self.predict_bag(b) for b in bags]


def fit_scpanel_predictor(
    bags_T: Sequence[BagExpressionInput],
    *,
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    n_screen: int = DEFAULT_SCPANEL_SCREEN_TOP,
    k_candidates: Sequence[int] = DEFAULT_SCPANEL_K_CANDIDATES,
    min_panel_coverage: float = DEFAULT_SCPANEL_MIN_COVERAGE,
    max_cells_per_bag_train: int = DEFAULT_MAX_CELLS_PER_BAG_TRAIN,
) -> ScPanelPredictorT:
    """Fit scPanel with 100% inner-fold encapsulation of screening, standardization, SVM-RFE, and aggregation."""
    t_start = time.perf_counter()

    eligible_bags = sorted(
        [b for b in bags_T if b.is_eligible],
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )
    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return ScPanelPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return ScPanelPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            dual_class_report=dual_report,
            fit_seconds=time.perf_counter() - t_start,
        )

    members: List[ScPanelFoldMember] = []
    oof_metas: List[BagMeta] = []
    oof_scores: List[float] = []
    oof_folds: List[int] = []

    for k, (tr_donors, va_donors) in enumerate(resolved_inner):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_bags = [b for b in eligible_bags if b.donor_uid in tr_set]
        tr_tum_bags = [b for b in tr_bags if b.tissue_type in {"PT", "LM"}]
        va_bags = [b for b in eligible_bags if b.donor_uid in va_set]

        # 1. Leak-free nested-CV selection of panel size k* strictly inside T_k
        #    (G_tr(tr_sub), CP10k norm, screening, scaling, SVM-RFE, and cell-level LinearSVC ALL inside tr_sub!)
        tr_metas = [_bag_meta(bag) for bag in tr_tum_bags]
        y_tr = np.asarray([1 if m.tissue_type == "LM" else 0 for m in tr_metas], dtype=np.int64)
        w_tr = compute_lesion_weights(tr_metas)
        donors_sha = hashlib.sha256(",".join(tr_donors).encode("utf-8")).hexdigest()[:16]

        k_star = _nested_select_panel_k_strictly_inside_Tk(
            tr_all_bags=tr_bags,
            tr_tum_bags=tr_tum_bags,
            tr_metas=tr_metas,
            y_tr=y_tr,
            fold_idx=k,
            n_screen=n_screen,
            k_candidates=k_candidates,
            min_panel_coverage=float(min_panel_coverage),
            max_cells_per_bag_train=max_cells_per_bag_train,
            seed_tokens=(k, donors_sha),
        )

        # 2. Construct full T_k training axis G_tr(T_k) & refit screening + RFE + cell-level LinearSVC with k*
        axis_genes, axis_sha = compute_inner_fold_train_axis(tr_bags)
        n_axis = len(axis_genes)
        seed_toks = (k, axis_sha[:16], donors_sha)

        tr_norm_mats = []
        bag_means_list: List[np.ndarray] = []
        for bag in tr_tum_bags:
            x_log, obs_g, _ = normalize_bag_on_gene_axis(bag, axis_genes, scale_factor=10000.0)
            if len(obs_g) != n_axis:
                raise RuntimeError(f"Train bag {bag.bag_key} missing genes from its own G_tr(T_k)")
            tr_norm_mats.append(x_log)
            bag_means_list.append(np.asarray(x_log.mean(axis=0), dtype=np.float64).ravel())
        x_bag_all = np.vstack(bag_means_list)  # (n_tr_tum, n_axis)

        _, ranked_axis_full = _screen_standardize_and_rfe_rank(
            x_bag_all,
            y_tr,
            w_tr,
            axis_genes=axis_genes,
            n_screen=n_screen,
            seed_tokens=("full", *seed_toks),
        )
        sel_axis_cols = ranked_axis_full[: min(int(k_star), len(ranked_axis_full))]
        sel_genes = tuple(axis_genes[int(i)] for i in sel_axis_cols)

        mu_cell, sd_cell, coef_vec, intercept_val = _fit_cell_level_svm_on_panel(
            tr_tum_bags,
            tr_norm_mats,
            tr_metas,
            w_tr,
            sel_axis_cols,
            max_cells_per_bag_train=max_cells_per_bag_train,
            fold_idx=k,
            axis_sha=axis_sha,
            seed_tokens=("final", *seed_toks),
        )

        mem = ScPanelFoldMember(
            fold_idx=k,
            train_axis_genes=axis_genes,
            train_axis_sha256=axis_sha,
            selected_panel_genes=sel_genes,
            panel_cell_mean=mu_cell,
            panel_cell_std=sd_cell,
            coef=coef_vec,
            intercept=intercept_val,
            min_panel_coverage=float(min_panel_coverage),
            n_params=int(len(sel_genes) + 1),
            train_donors=tuple(tr_donors),
        )
        members.append(mem)

        # Evaluate inner validation fold V_k strictly out-of-fold!
        for vbag in va_bags:
            res = mem.predict_bag(vbag)
            if res["gate_passed"]:
                oof_metas.append(_bag_meta(vbag))
                oof_scores.append(float(res["raw_score"]))
                oof_folds.append(k)

    if not oof_metas:
        return ScPanelPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    all_w = compute_lesion_weights(oof_metas)
    tum_m = np.asarray([m.tissue_type in {"PT", "LM"} for m in oof_metas], dtype=bool)
    oof_arr = np.asarray(oof_scores, dtype=np.float64)
    tum_scores = oof_arr[tum_m]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in oof_metas], dtype=np.float64)[tum_m]
    tum_w = all_w[tum_m]

    if not (np.any(tum_y == 0.0) and np.any(tum_y == 1.0)):
        return ScPanelPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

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
        for meta, sc, fk, wb in zip(oof_metas, oof_arr, oof_folds, all_w)
    ]

    stability = compute_panel_jaccard_summary([m.selected_panel_genes for m in members])

    return ScPanelPredictorT(
        status=MODEL_STATUS_OK,
        members=members,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_s75,
        oof_achieved_sens75=ach_s75,
        oof_predictions=oof_rows,
        panel_stability=stability,
        dual_class_report=dual_report,
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=int(round(float(np.mean([m.n_params for m in members])))),
    )

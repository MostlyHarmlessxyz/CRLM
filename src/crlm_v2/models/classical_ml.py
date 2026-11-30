"""Classical ML bag-mean baselines (ElasticNet, LinearSVM + OOF Platt, RandomForest, XGBoost).

Implements V2.7 Master Specification §1.3 item 6 & Part 04 §1:
- Runs on both `PCA-32` and `scGPT-512` bag means computed STRICTLY inside each inner training fold
  `T_k = T \\ V_k` (zero validation or test leakage into gene axis, HVG, PCA, or scalers!).
- Enforces the exact per-inner-fold & merged OOF dual-class hard gate (`MODEL_NE_DEGENERATE_INNER_OR_OOF`),
  Task A hierarchical tumor lesion weights `w_{i,t,l}`, inner-fold OOF hyperparameter selection with
  hard `Sens_LM >= 0.50` feasibility filter + deterministic tie-break, shared weighted regularized
  inner-OOF Platt calibration `(a_T, c_T)`, and dual frozen working points (`tau_raw_0 = 0.0` and
  `tau_raw_sens75`).
- ALL integer RNG seeds are derived strictly via `derive_seed32()` with canonical component prefixes
  from `configs/rng_adapters.yaml` (`sklearn_logreg`, `sklearn_linsvc`, `sklearn_rf`, `xgboost`).
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from crlm_v2.encoders.fold_pca import (
    BagExpressionInput,
    FoldPCAEncoder,
    PCA_DEFAULT_N_COMPONENTS,
    PCA_DEFAULT_N_HVG,
    compute_inner_fold_train_axis,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import derive_seed32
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


CLASSICAL_MODEL_NAMES: Tuple[str, ...] = (
    "ElasticNet",
    "LinearSVM",
    "RandomForest",
    "XGBoost",
)

_LOGREG_SUPPORTS_PENALTY_ELASTICNET: bool = (
    "penalty" in inspect.signature(LogisticRegression.__init__).parameters
    and inspect.signature(LogisticRegression.__init__).parameters["penalty"].default != "deprecated"
)


def _logit_clip(prob: float, eps: float = 1e-4) -> float:
    p = min(max(float(prob), eps), 1.0 - eps)
    return float(math.log(p / (1.0 - p)))


def build_elasticnet_logreg(
    *,
    c_val: float,
    l1_ratio: float,
    random_state: int,
    max_iter: int = 2000,
) -> LogisticRegression:
    """Version-safe ElasticNet LogisticRegression compatible with sklearn 1.5–1.9+."""
    kwargs: Dict[str, Any] = {
        "C": float(c_val),
        "l1_ratio": float(l1_ratio),
        "solver": "saga",
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    if _LOGREG_SUPPORTS_PENALTY_ELASTICNET:
        kwargs["penalty"] = "elasticnet"
    return LogisticRegression(**kwargs)


def build_l2_logreg(
    *,
    c_val: float,
    random_state: int,
    max_iter: int = 2000,
) -> LogisticRegression:
    """Version-safe L2 LogisticRegression compatible with sklearn 1.5–1.9+."""
    kwargs: Dict[str, Any] = {
        "C": float(c_val),
        "solver": "lbfgs",
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    if _LOGREG_SUPPORTS_PENALTY_ELASTICNET:
        kwargs["penalty"] = "l2"
    else:
        kwargs["l1_ratio"] = 0.0
    return LogisticRegression(**kwargs)


@dataclass(frozen=True)
class ClassicalHyperparam:
    """Deterministic hyperparameter specification for classical ML models."""

    model_name: str
    params: Tuple[Tuple[str, Any], ...]

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.params)

    def tag(self) -> str:
        return "_".join(f"{k}={v}" for k, v in self.params)

    def tie_break_key(self) -> Tuple[Any, ...]:
        # Prefer stronger regularization (smaller C, larger reg_lambda, shallower depth, larger leaf)
        d = self.as_dict()
        if self.model_name == "ElasticNet":
            return (float(d["C"]), -float(d["l1_ratio"]))
        if self.model_name == "LinearSVM":
            return (float(d["C"]),)
        if self.model_name == "RandomForest":
            md = 999 if d["max_depth"] is None else int(d["max_depth"])
            return (md, -int(d["min_samples_leaf"]))
        if self.model_name == "XGBoost":
            return (-float(d["reg_lambda"]), int(d["max_depth"]), float(d["learning_rate"]))
        return (self.tag(),)


def build_classical_grid(model_name: str) -> List[ClassicalHyperparam]:
    """Return canonical deterministic hyperparameter grid for each classical baseline."""
    if model_name == "ElasticNet":
        # With exact normalized Task A weights summing to 1.0, sweep C across strong-to-light regularization
        return [
            ClassicalHyperparam(model_name, (("C", c_v), ("l1_ratio", l1_r)))
            for c_v, l1_r in itertools.product((1.0, 10.0, 100.0), (0.2, 0.5, 0.8))
        ]
    if model_name == "LinearSVM":
        return [
            ClassicalHyperparam(model_name, (("C", c_v),))
            for c_v in (0.1, 1.0, 10.0, 100.0)
        ]
    if model_name == "RandomForest":
        return [
            ClassicalHyperparam(model_name, (("max_depth", md), ("min_samples_leaf", msl)))
            for md, msl in itertools.product((3, 6, None), (1, 2))
        ]
    if model_name == "XGBoost":
        return [
            ClassicalHyperparam(
                model_name,
                (("learning_rate", lr), ("max_depth", md), ("reg_lambda", rl)),
            )
            for md, lr, rl in itertools.product((2, 4), (0.05, 0.1), (0.1, 1.0))
        ]
    raise ValueError(f"Unknown classical model_name={model_name!r}; expected one of {CLASSICAL_MODEL_NAMES}")


def _count_estimator_params(model_name: str, estimator: Any, in_dim: int) -> int:
    if model_name in {"ElasticNet", "LinearSVM"}:
        return int(in_dim + 1)
    if model_name == "RandomForest":
        return int(sum(int(t.tree_.node_count) for t in estimator.estimators_))
    if model_name == "XGBoost":
        try:
            df = estimator.get_booster().trees_to_dataframe()
            return int(len(df))
        except Exception:
            return int(getattr(estimator, "n_estimators", 100) * 8)
    return int(in_dim + 1)


def _fit_single_classical_estimator(
    model_name: str,
    hp: ClassicalHyperparam,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weight: np.ndarray,
    *,
    seed_tokens: Sequence[object],
) -> Any:
    """Fit one classical estimator strictly on inner training fold standardized tumor bag means."""
    d = hp.as_dict()
    # Pass exact normalized Task A lesion weights summing to 1.0 (zero len(y) rescaling across folds/lineages!)
    w_sum = float(np.sum(sample_weight))
    w_norm = (
        (sample_weight / w_sum).astype(np.float64)
        if w_sum > 0.0
        else np.full(len(y_tr), 1.0 / float(max(1, len(y_tr))), dtype=np.float64)
    )

    if model_name == "ElasticNet":
        seed = derive_seed32("sklearn_logreg", *seed_tokens)
        est = build_elasticnet_logreg(
            c_val=float(d["C"]),
            l1_ratio=float(d["l1_ratio"]),
            random_state=seed,
            max_iter=3000,
        )
        est.fit(x_tr, y_tr, sample_weight=w_norm)
        return est

    if model_name == "LinearSVM":
        seed = derive_seed32("sklearn_linsvc", *seed_tokens)
        est = LinearSVC(
            C=float(d["C"]),
            dual="auto",
            max_iter=5000,
            random_state=seed,
        )
        est.fit(x_tr, y_tr, sample_weight=w_norm)
        return est

    if model_name == "RandomForest":
        seed = derive_seed32("sklearn_rf", *seed_tokens)
        est = RandomForestClassifier(
            n_estimators=200,
            max_depth=d["max_depth"],
            min_samples_leaf=int(d["min_samples_leaf"]),
            n_jobs=1,
            random_state=seed,
        )
        est.fit(x_tr, y_tr, sample_weight=w_norm)
        return est

    if model_name == "XGBoost":
        seed = derive_seed32("xgboost", *seed_tokens)
        est = XGBClassifier(
            n_estimators=100,
            max_depth=int(d["max_depth"]),
            learning_rate=float(d["learning_rate"]),
            reg_lambda=float(d["reg_lambda"]),
            subsample=0.8,
            colsample_bytree=0.8,
            # Fixed invariant fraction of total normalized Task A weight (sum=1.0), independent of fold size
            min_child_weight=1e-3,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
        )
        est.fit(x_tr, y_tr, sample_weight=w_norm)
        return est

    raise ValueError(f"Unsupported classical model_name={model_name!r}")


def _score_single_classical_estimator(
    model_name: str,
    estimator: Any,
    x_vec: np.ndarray,
) -> float:
    """Return raw decision score `s_k(b)` (0.0 decision boundary) for one standardized bag mean."""
    x2 = np.asarray(x_vec, dtype=np.float64).reshape(1, -1)
    if model_name in {"ElasticNet", "LinearSVM"}:
        return float(np.asarray(estimator.decision_function(x2), dtype=np.float64).ravel()[0])
    if model_name == "RandomForest":
        proba = estimator.predict_proba(x2)[0]
        # Class 1 column index
        classes = list(estimator.classes_)
        pos_idx = classes.index(1) if 1 in classes else (len(classes) - 1)
        return _logit_clip(float(proba[pos_idx]), eps=1e-4)
    if model_name == "XGBoost":
        margin = estimator.predict(x2, output_margin=True)
        return float(np.asarray(margin, dtype=np.float64).ravel()[0])
    raise ValueError(f"Unsupported classical model_name={model_name!r}")


@dataclass
class ClassicalFoldMember:
    """One inner-fold classical baseline member fit strictly on T_k = T \\ V_k."""

    fold_idx: int
    model_name: str
    representation: str
    hyperparam: ClassicalHyperparam
    train_axis_genes: Tuple[str, ...]
    train_axis_sha256: str
    pca_encoder: Optional[FoldPCAEncoder]
    scaler_mean: np.ndarray  # (in_dim,) float64
    scaler_std: np.ndarray  # (in_dim,) float64
    estimator: Any
    in_dim: int
    n_params: int
    train_donors: Tuple[str, ...] = ()

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        precomputed_emb: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if precomputed_emb is not None:
            emb = np.asarray(precomputed_emb, dtype=np.float64)
        elif self.representation.startswith("PCA"):
            assert self.pca_encoder is not None
            tr = self.pca_encoder.transform_bag(bag, return_z_observed=False)
            if not tr.gate_passed or tr.embeddings is None:
                return {"gate_passed": False, "abstain_reason": tr.abstain_reason}
            emb = np.asarray(tr.embeddings, dtype=np.float64)
        elif self.representation.startswith("scGPT"):
            if mmap_cache is not None and scgpt_encoder is not None:
                ent = mmap_cache.get_or_encode_scgpt_bags(
                    [bag],
                    encoder=scgpt_encoder,
                    train_axis_genes=self.train_axis_genes,
                    train_axis_k_sha=self.train_axis_sha256,
                )[bag.bag_key]
                if not ent.gate_passed or ent.embeddings is None:
                    return {"gate_passed": False, "abstain_reason": ent.abstain_reason}
                emb = np.asarray(ent.embeddings, dtype=np.float64)
            elif scgpt_encoder is not None:
                res = scgpt_encoder.encode_bag(
                    bag,
                    train_axis_genes=self.train_axis_genes,
                    train_axis_k_sha=self.train_axis_sha256,
                )
                if not res.gate_passed or res.embeddings is None:
                    return {"gate_passed": False, "abstain_reason": res.abstain_reason}
                emb = np.asarray(res.embeddings, dtype=np.float64)
            else:
                raise ValueError("scgpt_encoder is required for scGPT classical prediction without precomputed_emb.")
        else:
            raise ValueError(f"Unsupported representation={self.representation!r}")

        if emb.shape[0] == 0:
            return {"gate_passed": False, "abstain_reason": "ABSTAIN_EMPTY_BAG"}

        bag_mean = np.mean(emb, axis=0, dtype=np.float64)
        z = (bag_mean - self.scaler_mean) / self.scaler_std
        raw_score = _score_single_classical_estimator(self.model_name, self.estimator, z)
        return {
            "gate_passed": True,
            "abstain_reason": None,
            "raw_score": float(raw_score),
        }


@dataclass
class ClassicalPredictorT:
    """Frozen 5-member classical ML ensemble matching PredictorT deployment semantics."""

    status: str
    model_name: str
    representation: str
    members: List[ClassicalFoldMember] = field(default_factory=list)
    best_hyperparam: Optional[ClassicalHyperparam] = None
    platt: Optional[PlattCalibrator] = None
    tau_raw_0: float = 0.0
    tau_raw_sens75: float = float("nan")
    oof_achieved_sens75: float = float("nan")
    sens50_feasibility_fallback: bool = False
    oof_predictions: List[Dict[str, Any]] = field(default_factory=list)
    dual_class_report: Dict[str, Any] = field(default_factory=dict)
    fit_seconds: float = 0.0
    trainable_params_per_member: int = 0

    @property
    def is_evaluable(self) -> bool:
        return self.status == MODEL_STATUS_OK and len(self.members) == 5

    def predict_bag(
        self,
        bag: BagExpressionInput,
        *,
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
        precomputed_member_embs: Optional[Sequence[Optional[np.ndarray]]] = None,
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

        member_scores: List[float] = []
        member_probs: List[float] = []
        for idx, mem in enumerate(self.members):
            pre_emb = precomputed_member_embs[idx] if precomputed_member_embs is not None else None
            res = mem.predict_bag(
                bag,
                scgpt_encoder=scgpt_encoder,
                mmap_cache=mmap_cache,
                precomputed_emb=pre_emb,
            )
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
        scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
        mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    ) -> List[BagPredictionResult]:
        return [
            self.predict_bag(b, scgpt_encoder=scgpt_encoder, mmap_cache=mmap_cache)
            for b in bags
        ]


def _evaluate_classical_oof_loss(
    oof_scores: np.ndarray,
    oof_metas: Sequence[BagMeta],
) -> Tuple[float, float]:
    """Compute weighted tumor BCE loss and weighted LM sensitivity at s >= 0 on inner OOF."""
    weights = compute_lesion_weights(oof_metas)
    tum_mask = np.asarray([m.tissue_type in {"PT", "LM"} for m in oof_metas], dtype=bool)
    if not np.any(tum_mask) or float(np.sum(weights[tum_mask])) <= 0.0:
        return float("inf"), 0.0

    s = np.asarray(oof_scores[tum_mask], dtype=np.float64)
    y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in oof_metas], dtype=np.float64)[tum_mask]
    w = weights[tum_mask]
    w_n = w / float(np.sum(w))
    bce = float(np.sum(w_n * (np.logaddexp(0.0, np.clip(s, -40.0, 40.0)) - y * np.clip(s, -40.0, 40.0))))

    lm_mask = y >= 0.5
    lm_w = float(np.sum(w_n[lm_mask]))
    sens_lm = float(np.sum(w_n[lm_mask] * (s[lm_mask] >= 0.0)) / lm_w) if lm_w > 0.0 else 0.0
    return bce, sens_lm


def fit_classical_predictor(
    bags_T: Sequence[BagExpressionInput],
    *,
    model_name: str,
    representation: str = "PCA-32",
    inner_splits: Optional[Sequence[Tuple[Sequence[str], Sequence[str]]]] = None,
    n_inner: int = 5,
    hp_grid: Optional[Sequence[ClassicalHyperparam]] = None,
    scgpt_encoder: Optional[ScGPTDeterministicEncoder] = None,
    mmap_cache: Optional[LazyMmapEmbeddingCache] = None,
    pca_fold_cache: Optional[Dict[Tuple[str, ...], FoldPCAEncoder]] = None,
    n_hvg: int = PCA_DEFAULT_N_HVG,
    n_components: int = PCA_DEFAULT_N_COMPONENTS,
) -> ClassicalPredictorT:
    """Fit one classical bag-mean baseline with strict inner-fold isolation & inner OOF Platt."""
    t_start = time.perf_counter()
    if model_name not in CLASSICAL_MODEL_NAMES:
        raise ValueError(f"Unknown model_name={model_name!r}; expected one of {CLASSICAL_MODEL_NAMES}")

    eligible_bags = sorted(
        [b for b in bags_T if b.is_eligible],
        key=lambda b: (b.cohort_id, b.donor_uid, b.tissue_type, b.lesion_uid, b.bag_key),
    )

    if len({b.donor_uid for b in eligible_bags}) < n_inner and inner_splits is None:
        return ClassicalPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report={"dual_class_ok": False, "reason": "fewer_donors_than_n_inner"},
            fit_seconds=time.perf_counter() - t_start,
        )

    resolved_inner = _build_inner_splits_for_T(eligible_bags, n_inner=n_inner, inner_splits=inner_splits)
    dual_ok, dual_report = _check_dual_class_gate(eligible_bags, resolved_inner)
    if not dual_ok:
        return ClassicalPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report=dual_report,
            fit_seconds=time.perf_counter() - t_start,
        )

    # Prepare per-inner-fold representations strictly from T_k = T \ V_k
    prepared: List[Dict[str, Any]] = []
    for k, (tr_donors, va_donors) in enumerate(resolved_inner):
        tr_set = set(tr_donors)
        va_set = set(va_donors)
        tr_bags = [b for b in eligible_bags if b.donor_uid in tr_set]
        va_bags = [b for b in eligible_bags if b.donor_uid in va_set]
        tr_tum_bags = [b for b in tr_bags if b.tissue_type in {"PT", "LM"}]

        pca_enc: Optional[FoldPCAEncoder] = None
        tr_means: List[np.ndarray] = []
        tr_metas: List[BagMeta] = []
        va_means: Dict[str, Optional[np.ndarray]] = {}

        if representation.startswith("PCA"):
            if pca_fold_cache is not None:
                tr_key = (
                    f"hvg{n_hvg}_c{n_components}",
                    *tuple(f"{b.bag_key}:{b.content_sha256()}" for b in tr_bags),
                )
                pca_enc = pca_fold_cache.get(tr_key)
                if pca_enc is None:
                    pca_enc = FoldPCAEncoder.fit(tr_bags, n_hvg=n_hvg, n_components=n_components)
                    pca_fold_cache[tr_key] = pca_enc
            else:
                pca_enc = FoldPCAEncoder.fit(tr_bags, n_hvg=n_hvg, n_components=n_components)
            axis_genes = pca_enc.train_axis_genes
            axis_sha = pca_enc.train_axis_sha256
            in_dim = pca_enc.n_components

            for bag in tr_tum_bags:
                res = pca_enc.transform_bag(bag, return_z_observed=False)
                if not res.gate_passed or res.embeddings is None:
                    raise RuntimeError(f"Train bag {bag.bag_key} failed PCA gate: {res.abstain_reason}")
                tr_means.append(np.mean(res.embeddings, axis=0, dtype=np.float64))
                tr_metas.append(_bag_meta(bag))
            for bag in va_bags:
                res = pca_enc.transform_bag(bag, return_z_observed=False)
                va_means[bag.bag_key] = (
                    np.mean(res.embeddings, axis=0, dtype=np.float64)
                    if (res.gate_passed and res.embeddings is not None)
                    else None
                )
        elif representation.startswith("scGPT"):
            if scgpt_encoder is None:
                raise ValueError("scgpt_encoder is required for scGPT classical baseline.")
            axis_genes, axis_sha = compute_inner_fold_train_axis(tr_bags)
            in_dim = scgpt_encoder.emb_dim

            if mmap_cache is not None:
                tr_entries = mmap_cache.get_or_encode_scgpt_bags(
                    tr_tum_bags,
                    encoder=scgpt_encoder,
                    train_axis_genes=axis_genes,
                    train_axis_k_sha=axis_sha,
                )
                for bag in tr_tum_bags:
                    ent = tr_entries[bag.bag_key]
                    if not ent.gate_passed or ent.embeddings is None:
                        raise RuntimeError(f"Train bag {bag.bag_key} failed scGPT gate: {ent.abstain_reason}")
                    tr_means.append(np.mean(ent.embeddings, axis=0, dtype=np.float64))
                    tr_metas.append(_bag_meta(bag))
                va_entries = mmap_cache.get_or_encode_scgpt_bags(
                    va_bags,
                    encoder=scgpt_encoder,
                    train_axis_genes=axis_genes,
                    train_axis_k_sha=axis_sha,
                )
                for bag in va_bags:
                    ent = va_entries[bag.bag_key]
                    va_means[bag.bag_key] = (
                        np.mean(ent.embeddings, axis=0, dtype=np.float64)
                        if (ent.gate_passed and ent.embeddings is not None)
                        else None
                    )
            else:
                for bag in tr_tum_bags:
                    res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                    if not res.gate_passed or res.embeddings is None:
                        raise RuntimeError(f"Train bag {bag.bag_key} failed scGPT gate: {res.abstain_reason}")
                    tr_means.append(np.mean(res.embeddings, axis=0, dtype=np.float64))
                    tr_metas.append(_bag_meta(bag))
                for bag in va_bags:
                    res = scgpt_encoder.encode_bag(bag, train_axis_genes=axis_genes, train_axis_k_sha=axis_sha)
                    va_means[bag.bag_key] = (
                        np.mean(res.embeddings, axis=0, dtype=np.float64)
                        if (res.gate_passed and res.embeddings is not None)
                        else None
                    )
        else:
            raise ValueError(f"Unsupported representation={representation!r}")

        x_tr_raw = np.vstack(tr_means).astype(np.float64, copy=False)
        mu = np.mean(x_tr_raw, axis=0)
        sd_raw = np.std(x_tr_raw, axis=0, ddof=0)
        sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
        x_tr_z = (x_tr_raw - mu) / sd
        y_tr = np.asarray([1 if m.tissue_type == "LM" else 0 for m in tr_metas], dtype=np.int64)
        w_tr = compute_lesion_weights(tr_metas)

        prepared.append(
            {
                "fold_idx": k,
                "train_donors": tuple(tr_donors),
                "train_axis_genes": axis_genes,
                "train_axis_sha256": axis_sha,
                "pca_encoder": pca_enc,
                "in_dim": in_dim,
                "mu": mu,
                "sd": sd,
                "x_tr_z": x_tr_z,
                "y_tr": y_tr,
                "w_tr": w_tr,
                "val_bags": va_bags,
                "val_means": va_means,
            }
        )

    grid = list(hp_grid) if hp_grid is not None else build_classical_grid(model_name)
    members_by_hp: Dict[ClassicalHyperparam, List[ClassicalFoldMember]] = {hp: [] for hp in grid}
    oof_metas_by_hp: Dict[ClassicalHyperparam, List[BagMeta]] = {hp: [] for hp in grid}
    oof_scores_by_hp: Dict[ClassicalHyperparam, List[float]] = {hp: [] for hp in grid}
    oof_folds_by_hp: Dict[ClassicalHyperparam, List[int]] = {hp: [] for hp in grid}

    for pf in prepared:
        k = int(pf["fold_idx"])
        donors_sha = hashlib.sha256(",".join(pf["train_donors"]).encode("utf-8")).hexdigest()[:16]
        for hp in grid:
            seed_toks = (model_name, representation, k, hp.tag(), pf["train_axis_sha256"][:16], donors_sha)
            est = _fit_single_classical_estimator(
                model_name,
                hp,
                pf["x_tr_z"],
                pf["y_tr"],
                pf["w_tr"],
                seed_tokens=seed_toks,
            )
            n_params = _count_estimator_params(model_name, est, pf["in_dim"])
            mem = ClassicalFoldMember(
                fold_idx=k,
                model_name=model_name,
                representation=representation,
                hyperparam=hp,
                train_axis_genes=pf["train_axis_genes"],
                train_axis_sha256=pf["train_axis_sha256"],
                pca_encoder=pf["pca_encoder"],
                scaler_mean=pf["mu"],
                scaler_std=pf["sd"],
                estimator=est,
                in_dim=pf["in_dim"],
                n_params=n_params,
                train_donors=pf["train_donors"],
            )
            members_by_hp[hp].append(mem)

            for vbag in pf["val_bags"]:
                vm = pf["val_means"].get(vbag.bag_key)
                if vm is None:
                    continue
                vz = (vm - pf["mu"]) / pf["sd"]
                sc = _score_single_classical_estimator(model_name, est, vz)
                oof_metas_by_hp[hp].append(_bag_meta(vbag))
                oof_scores_by_hp[hp].append(sc)
                oof_folds_by_hp[hp].append(k)

    # Select hyperparameter with hard Sens_LM >= 0.50 feasibility filter -> min weighted BCE -> tie-break
    eval_list: List[Tuple[ClassicalHyperparam, float, float]] = []
    for hp in grid:
        arr = np.asarray(oof_scores_by_hp[hp], dtype=np.float64)
        bce, sens_lm = _evaluate_classical_oof_loss(arr, oof_metas_by_hp[hp])
        eval_list.append((hp, bce, sens_lm))

    feasible = [item for item in eval_list if item[2] >= SENS_FEASIBILITY_MIN - 1e-12]
    used_fb = False
    if not feasible:
        used_fb = True
        max_sens = max(item[2] for item in eval_list)
        feasible = [item for item in eval_list if item[2] >= max_sens - 1e-12]

    min_bce = min(item[1] for item in feasible)
    tied = [item for item in feasible if item[1] <= min_bce + GAMMA_TIE_TOL]
    best_hp = min(tied, key=lambda item: item[0].tie_break_key())[0]

    best_members = members_by_hp[best_hp]
    best_metas = oof_metas_by_hp[best_hp]
    best_scores = np.asarray(oof_scores_by_hp[best_hp], dtype=np.float64)
    best_folds = oof_folds_by_hp[best_hp]

    all_w = compute_lesion_weights(best_metas)
    tum_mask = np.asarray([m.tissue_type in {"PT", "LM"} for m in best_metas], dtype=bool)
    tum_scores = best_scores[tum_mask]
    tum_y = np.asarray([1.0 if m.tissue_type == "LM" else 0.0 for m in best_metas], dtype=np.float64)[tum_mask]
    tum_w = all_w[tum_mask]

    if not (np.any(tum_y == 0.0) and np.any(tum_y == 1.0)):
        return ClassicalPredictorT(
            status=MODEL_STATUS_DEGENERATE,
            model_name=model_name,
            representation=representation,
            dual_class_report={**dual_report, "post_gate_oof_dual_class_ok": False},
            fit_seconds=time.perf_counter() - t_start,
        )

    platt = fit_regularized_platt(tum_scores, tum_y, tum_w)
    tau_sens75, achieved_s75 = compute_oof_matched_sensitivity_threshold(
        tum_scores, tum_y, tum_w, target_sens=TARGET_MATCHED_SENS
    )

    oof_rows: List[Dict[str, Any]] = []
    for meta, sc, fk, wb in zip(best_metas, best_scores, best_folds, all_w):
        oof_rows.append(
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
                "y_hat_sens75": 1 if float(sc) >= tau_sens75 else 0,
                "lesion_weight": float(wb),
            }
        )

    mean_params = int(round(float(np.mean([m.n_params for m in best_members])))) if best_members else 0

    return ClassicalPredictorT(
        status=MODEL_STATUS_OK,
        model_name=model_name,
        representation=representation,
        members=best_members,
        best_hyperparam=best_hp,
        platt=platt,
        tau_raw_0=0.0,
        tau_raw_sens75=tau_sens75,
        oof_achieved_sens75=achieved_s75,
        sens50_feasibility_fallback=used_fb,
        oof_predictions=oof_rows,
        dual_class_report=dual_report,
        fit_seconds=time.perf_counter() - t_start,
        trainable_params_per_member=mean_params,
    )

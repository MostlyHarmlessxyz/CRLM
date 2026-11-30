"""Test 2 (M4_TIER0_TIER1): Exact outer D_f (2A) and inner V_k fixed-(k, gamma) (2B) holdout dependency scope."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
import scipy.sparse as sp

from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.models.fit_operator import HyperparamGamma, fit, fit_inner_member


def _build_synthetic_cohort_bags(
    n_donors: int = 12,
    n_genes: int = 80,
    cells_per_bag: int = 18,
    seed_tag: str = "test02_synth_v1",
) -> Tuple[List[BagExpressionInput], List[str]]:
    rng = make_numpy_rng("test_02_synth", seed_tag)
    genes = [f"GENE{i:03d}" for i in range(n_genes)] + ["MT-ND1", "RPS2", "IGHV1-2"]
    genes_arr = np.asarray(genes, dtype=object)
    measured = frozenset(genes)

    bags: List[BagExpressionInput] = []
    for d_idx in range(n_donors):
        cohort = "SYNTH_A" if d_idx < n_donors // 2 else "SYNTH_B"
        donor_uid = f"{cohort}::D{d_idx:02d}"
        # Every donor has PT, LM; half also have NC, NL
        tissues = ["PT", "LM", "NC", "NL"] if d_idx % 2 == 0 else ["PT", "LM"]
        for tissue in tissues:
            # Generate deterministic sparse-like non-negative count matrix with LM signal on first 10 genes
            base_rate = 2.0 + 0.5 * (d_idx % 3)
            mat = rng.poisson(lam=base_rate, size=(cells_per_bag, len(genes))).astype(np.int32)
            if tissue == "LM":
                mat[:, :10] += rng.poisson(lam=6.0, size=(cells_per_bag, 10)).astype(np.int32)
            elif tissue == "NL":
                mat[:, 10:20] += rng.poisson(lam=3.0, size=(cells_per_bag, 10)).astype(np.int32)
            barcodes = np.asarray([f"{donor_uid}_{tissue}_C{c:03d}" for c in range(cells_per_bag)], dtype=object)
            bags.append(
                BagExpressionInput(
                    cohort_id=cohort,
                    donor_uid=donor_uid,
                    tissue_type=tissue,
                    lesion_uid=f"{donor_uid}::{tissue}::L1",
                    library_uid=f"{donor_uid}::{tissue}::LIB1",
                    lineage="Myeloid",
                    barcodes=barcodes,
                    genes=genes_arr.copy(),
                    matrix=sp.csr_matrix(mat),
                    value_scale="raw_counts",
                    measured_genes=measured,
                    is_eligible=True,
                )
            )
    return bags, genes


def _tamper_bags_for_donors(
    bags: Sequence[BagExpressionInput],
    target_donors: set[str],
    seed_tag: str = "tamper_v1",
) -> List[BagExpressionInput]:
    """Heavily tamper expression values, feature headers, measured masks, and tissue labels for `target_donors`."""
    rng = make_numpy_rng("test_02_tamper", seed_tag)
    tampered: List[BagExpressionInput] = []
    flip_map = {"PT": "LM", "LM": "PT", "NC": "NL", "NL": "NC"}

    for b in bags:
        if b.donor_uid not in target_donors:
            tampered.append(b)
            continue
        dense = b.matrix.toarray().astype(np.int32, copy=True)
        # Drop last 5 nuclear genes and radically corrupt expression values
        keep_n = max(20, dense.shape[1] - 8)
        dense = dense[:, :keep_n] * 17 + rng.integers(5, 50, size=(dense.shape[0], keep_n), dtype=np.int32)
        new_genes = b.genes[:keep_n].copy()
        new_measured = frozenset(str(g) for g in new_genes)
        tampered.append(
            BagExpressionInput(
                cohort_id=b.cohort_id,
                donor_uid=b.donor_uid,
                tissue_type=flip_map[b.tissue_type],
                lesion_uid=b.lesion_uid,
                library_uid=b.library_uid,
                lineage=b.lineage,
                barcodes=b.barcodes.copy(),
                genes=new_genes,
                matrix=sp.csr_matrix(dense),
                value_scale=b.value_scale,
                measured_genes=new_measured,
                is_eligible=True,
            )
        )
    return tampered


def test_outer_and_inner_holdout_exact_dependency_scope(tmp_path: Path) -> None:
    """Canonical Test 2: 2A outer D_f bitwise invariance AND 2B inner V_k fixed-(k, gamma) exact member invariance."""
    all_bags, all_genes = _build_synthetic_cohort_bags(n_donors=12, n_genes=72, cells_per_bag=16)
    all_donors = sorted({b.donor_uid for b in all_bags})

    # Partition into outer holdout D_f (2 donors) and outer train D_{-f} (10 donors)
    outer_holdout = set(all_donors[:2])
    outer_train_donors = all_donors[2:]
    assert len(outer_train_donors) == 10

    # Fixed 5 inner folds over D_{-f} (2 donors per inner val fold)
    fixed_inner_splits: List[Tuple[List[str], List[str]]] = []
    for k in range(5):
        va = outer_train_donors[2 * k : 2 * k + 2]
        tr = [d for d in outer_train_donors if d not in set(va)]
        fixed_inner_splits.append((tr, va))

    small_grid = [
        HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3),
        HyperparamGamma(0.50, 0.25, 0.25, 0.25, 1e-2),
    ]

    # ------------------------------------------------------------------
    # Assertion 2A: Perturbing outer holdout D_f after cold cache reset
    # MUST leave ALL of fit(D_{-f}) bitwise identical (PCA-32 AND scGPT)!
    # ------------------------------------------------------------------
    synth_scgpt = ScGPTDeterministicEncoder.build_synthetic_for_testing(
        [g for g in all_genes if not g.startswith(("MT-", "RPS", "IGHV"))],
        d_model=16,
        nhead=4,
        nlayers=1,
        dropout=0.2,
        min_vocab_genes=20,
        min_vocab_fraction=0.80,
        max_gene_tokens=40,
    )

    for rep in ("PCA-32", "scGPT-16"):
        cache_dir_1 = tmp_path / f"cache_2a_orig_{rep}"
        cache_dir_2 = tmp_path / f"cache_2a_tamper_{rep}"
        cache_1 = LazyMmapEmbeddingCache(cache_dir_1, stage="M4_TIER0_TIER1") if rep.startswith("scGPT") else None
        cache_2 = LazyMmapEmbeddingCache(cache_dir_2, stage="M4_TIER0_TIER1") if rep.startswith("scGPT") else None

        bags_train_orig = [b for b in all_bags if b.donor_uid not in outer_holdout]
        tampered_all = _tamper_bags_for_donors(all_bags, outer_holdout, seed_tag="outer_Df_tamper")
        bags_train_after = [b for b in tampered_all if b.donor_uid not in outer_holdout]

        pred_1 = fit(
            bags_train_orig,
            model_name="PairedBgMIL",
            representation=rep,
            inner_splits=fixed_inner_splits,
            gamma_grid=small_grid,
            scgpt_encoder=synth_scgpt if rep.startswith("scGPT") else None,
            mmap_cache=cache_1,
            n_hvg=40,
            n_components=8,
            n_steps=15,
        )
        # Clear cold cache directory completely before second run
        if cache_dir_2.exists():
            shutil.rmtree(cache_dir_2)
        pred_2 = fit(
            bags_train_after,
            model_name="PairedBgMIL",
            representation=rep,
            inner_splits=fixed_inner_splits,
            gamma_grid=small_grid,
            scgpt_encoder=synth_scgpt if rep.startswith("scGPT") else None,
            mmap_cache=cache_2,
            n_hvg=40,
            n_components=8,
            n_steps=15,
        )

        assert pred_1.is_evaluable and pred_2.is_evaluable
        assert pred_1.predictor_sha256() == pred_2.predictor_sha256(), f"2A failed for {rep}: predictor digest changed!"
        assert pred_1.gamma_star == pred_2.gamma_star
        assert pred_1.platt == pred_2.platt
        assert pred_1.tau_raw_sens75 == pred_2.tau_raw_sens75
        assert [m.state_sha256() for m in pred_1.members] == [m.state_sha256() for m in pred_2.members]
        assert pred_1.oof_predictions == pred_2.oof_predictions

    # ------------------------------------------------------------------
    # Assertion 2B: Perturbing inner validation fold V_k (k=0) with fixed
    # splits and fixed (k=0, gamma) MUST leave ONLY member k=0's training
    # axis, PCA/preprocessing, and weights bitwise identical, while other
    # members j != 0 (trained on sets containing V_0) and OOF DO change!
    # ------------------------------------------------------------------
    bags_T = [b for b in all_bags if b.donor_uid not in outer_holdout]
    v0_donors = set(fixed_inner_splits[0][1])
    bags_T_tampered_v0 = _tamper_bags_for_donors(bags_T, v0_donors, seed_tag="inner_V0_tamper")

    fixed_gamma = HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)

    # Direct inner-member invariance check on fold k=0
    tr0_orig = [b for b in bags_T if b.donor_uid not in v0_donors]
    tr0_after = [b for b in bags_T_tampered_v0 if b.donor_uid not in v0_donors]
    mem0_orig = fit_inner_member(
        tr0_orig, fold_idx=0, gamma=fixed_gamma, model_name="PairedBgMIL", representation="PCA-32", n_hvg=40, n_components=8, n_steps=15
    )
    mem0_after = fit_inner_member(
        tr0_after, fold_idx=0, gamma=fixed_gamma, model_name="PairedBgMIL", representation="PCA-32", n_hvg=40, n_components=8, n_steps=15
    )
    assert mem0_orig.train_axis_sha256 == mem0_after.train_axis_sha256
    assert mem0_orig.pca_encoder is not None and mem0_after.pca_encoder is not None
    assert mem0_orig.pca_encoder.state_sha256() == mem0_after.pca_encoder.state_sha256()
    assert mem0_orig.state_sha256() == mem0_after.state_sha256()

    # Full fit(T) with fixed single-gamma grid: member 0 MUST stay bit-identical, while member 1 & OOF change!
    full_orig = fit(
        bags_T,
        model_name="PairedBgMIL",
        representation="PCA-32",
        inner_splits=fixed_inner_splits,
        gamma_grid=[fixed_gamma],
        n_hvg=40,
        n_components=8,
        n_steps=15,
    )
    full_after = fit(
        bags_T_tampered_v0,
        model_name="PairedBgMIL",
        representation="PCA-32",
        inner_splits=fixed_inner_splits,
        gamma_grid=[fixed_gamma],
        n_hvg=40,
        n_components=8,
        n_steps=15,
    )
    assert full_orig.is_evaluable and full_after.is_evaluable
    # Member k=0 (trained strictly on T \ V_0) MUST be bitwise invariant!
    assert full_orig.members[0].train_axis_sha256 == full_after.members[0].train_axis_sha256
    assert full_orig.members[0].pca_encoder is not None and full_after.members[0].pca_encoder is not None
    assert full_orig.members[0].pca_encoder.state_sha256() == full_after.members[0].pca_encoder.state_sha256()
    assert full_orig.members[0].state_sha256() == full_after.members[0].state_sha256()
    assert full_orig.members[0].state_sha256() == mem0_orig.state_sha256()

    # Other members j != 0 include V_0 in their training set T \ V_j -> their axis/weights MUST change!
    for j in range(1, 5):
        assert full_orig.members[j].train_axis_sha256 != full_after.members[j].train_axis_sha256
        assert full_orig.members[j].state_sha256() != full_after.members[j].state_sha256()

    # OOF scores and Platt calibrator legitimately reflect the tampered V_0
    assert full_orig.oof_predictions != full_after.oof_predictions

    # ------------------------------------------------------------------
    # Assertion 2C (P0 #2 regression): Candidate gamma MUST be strictly
    # independent of neighboring candidates in the batched grid!
    # Running fixed_gamma alone, first in [fixed_gamma, alt], and second
    # in [alt, fixed_gamma] MUST yield matching member weights & OOF J!
    # ------------------------------------------------------------------
    alt_gamma = HyperparamGamma(0.50, 0.50, 0.25, 0.25, 1e-2)
    fit_first = fit(
        bags_T,
        model_name="PairedBgMIL",
        representation="PCA-32",
        inner_splits=fixed_inner_splits,
        gamma_grid=[fixed_gamma, alt_gamma],
        n_hvg=40,
        n_components=8,
        n_steps=15,
    )
    fit_second = fit(
        bags_T,
        model_name="PairedBgMIL",
        representation="PCA-32",
        inner_splits=fixed_inner_splits,
        gamma_grid=[alt_gamma, fixed_gamma],
        n_hvg=40,
        n_components=8,
        n_steps=15,
    )
    eval_alone = [e for e in full_orig.grid_evaluations if e.gamma == fixed_gamma][0]
    eval_first = [e for e in fit_first.grid_evaluations if e.gamma == fixed_gamma][0]
    eval_second = [e for e in fit_second.grid_evaluations if e.gamma == fixed_gamma][0]
    # LITERAL 0.0 exact bit-for-bit invariance across grid position (alone vs first vs second)!
    assert eval_alone.j_score == eval_first.j_score, (
        f"Grid neighbor coupling (alone vs first): {eval_alone.j_score} vs {eval_first.j_score}"
    )
    assert eval_alone.j_score == eval_second.j_score, (
        f"Grid neighbor coupling (alone vs second): {eval_alone.j_score} vs {eval_second.j_score}"
    )
    assert eval_first.j_score == eval_second.j_score
    if fit_first.gamma_star == fixed_gamma and fit_second.gamma_star == fixed_gamma:
        assert [m.state_sha256() for m in full_orig.members] == [m.state_sha256() for m in fit_first.members]
        assert [m.state_sha256() for m in full_orig.members] == [m.state_sha256() for m in fit_second.members]

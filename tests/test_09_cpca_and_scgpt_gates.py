"""Test 9 (M4_TIER0_TIER1): Exact full-gene PCA parity, sigma_min < 0.50 abstention, Ridge-CPCA attribution sum == s_b - beta_0, scGPT <8000 vocab gate."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pytest
import scipy.sparse as sp

from crlm_v2.encoders.fold_pca import (
    ABSTAIN_PCA_CONDITIONING,
    ABSTAIN_PCA_COVERAGE,
    BagExpressionInput,
    FoldPCAEncoder,
    normalize_bag_on_gene_axis,
)
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import (
    ABSTAIN_SCGPT_VOCAB_COVERAGE,
    SCGPT_MIN_VOCAB_FRACTION,
    SCGPT_MIN_VOCAB_GENES,
    ScGPTDeterministicEncoder,
)
from crlm_v2.infra.determinism import make_numpy_rng
from crlm_v2.models.fit_operator import HyperparamGamma, fit
from crlm_v2.models.paired_bg_mil import build_mil_model


def _make_pca_test_bags(n_genes: int = 120, n_bags: int = 6, cells_per_bag: int = 40) -> List[BagExpressionInput]:
    rng = make_numpy_rng("test_09_pca_v1")
    genes = [f"GENE{i:03d}" for i in range(n_genes)] + ["MT-CO1", "RPL10", "HBB", "TRAV1-1"]
    genes_arr = np.asarray(genes, dtype=object)
    measured = frozenset(genes)
    bags: List[BagExpressionInput] = []

    for b_i in range(n_bags):
        # Construct structured gene co-expression + 1 high-variance dedicated marker gene (GENE000)
        latent = rng.standard_normal((cells_per_bag, 4))
        loadings = rng.standard_normal((4, len(genes))) * 0.4
        rates = np.exp(1.0 + latent @ loadings)
        mat = rng.poisson(lam=np.clip(rates, 0.05, 50.0)).astype(np.int32)
        # Make GENE000 + GENE001 strongly concentrated on an independent PC direction so masking them collapses sigma_min!
        signal_col = rng.poisson(lam=25.0, size=cells_per_bag).astype(np.int32)
        mat[:, 0] = signal_col * 3 + 1
        mat[:, 1] = signal_col * 3 + 2
        donor = f"SYNTH::D{b_i // 2}"
        tissue = "PT" if b_i % 2 == 0 else "LM"
        bcs = np.asarray([f"{donor}_{tissue}_{c}" for c in range(cells_per_bag)], dtype=object)
        bags.append(
            BagExpressionInput(
                cohort_id="SYNTH",
                donor_uid=donor,
                tissue_type=tissue,
                lesion_uid=f"{donor}::{tissue}::L1",
                library_uid=f"{donor}::{tissue}::LIB1",
                lineage="Myeloid",
                barcodes=bcs,
                genes=genes_arr.copy(),
                matrix=sp.csr_matrix(mat),
                value_scale="raw_counts",
                measured_genes=measured,
                is_eligible=True,
            )
        )
    return bags


def test_cpca_exact_full_and_scgpt_vocab_gate(tmp_path: Path) -> None:
    """Canonical Test 9: full-gene PCA parity, sigma_min<0.50 abstention, exact missing-gene attribution sum == s_b - beta_0, scGPT <8000 vocab gate."""
    bags = _make_pca_test_bags(n_genes=120, n_bags=10, cells_per_bag=40)
    enc = FoldPCAEncoder.fit(bags, n_hvg=100, n_components=12)

    # Excluded prefixes MUST be absent from train_axis_genes and hvg_genes
    assert not any(g.startswith(("MT-", "RPS", "RPL", "HBA", "HBB", "TRAV", "IGHV")) for g in enc.train_axis_genes)
    assert enc.n_hvg == 100 and enc.n_components == 12

    # ------------------------------------------------------------------
    # 1. Exact full-gene PCA parity (zero ridge shrinkage when all HVGs measured)
    # ------------------------------------------------------------------
    test_bag = bags[0]
    tr_full = enc.transform_bag(test_bag, return_z_observed=True)
    assert tr_full.gate_passed is True
    assert tr_full.used_ridge_cpca is False
    assert tr_full.r_cov == 1.0
    assert abs(tr_full.sigma_min - 1.0) < 1e-10
    assert tr_full.projection_operator is not None and tr_full.embeddings is not None

    # Exact parity against direct (X_hvg - mu)/sigma @ V_k
    x_log, obs_axis, _ = normalize_bag_on_gene_axis(test_bag, enc.train_axis_genes)
    idx_map = {g: i for i, g in enumerate(obs_axis)}
    x_hvg = x_log[:, [idx_map[g] for g in enc.hvg_genes]].toarray()
    z_direct = (x_hvg - enc.mean) / enc.std
    emb_direct = (z_direct @ enc.components).astype(np.float32)
    assert float(np.max(np.abs(tr_full.embeddings - emb_direct))) < 1e-6
    assert float(np.max(np.abs(tr_full.projection_operator - enc.components.T))) == 0.0

    # ------------------------------------------------------------------
    # 2. High-loading masking -> sigma_min(V_{k,O}^T V_{k,O}) < 0.50 abstention
    #    even when r_cov >= 0.95! Also verify r_cov < 0.95 abstention.
    # ------------------------------------------------------------------
    # Find the top 4 HVGs with highest squared loading on PC 0 (4/100 masked => r_cov = 0.96 >= 0.95!)
    # Construct a custom FoldPCAEncoder with an explicit high-loading PC so 3 masked genes drop sigma_min < 0.50
    v_sharp = np.zeros((100, 12), dtype=np.float64)
    # PC 0 concentrates 90% of its squared norm on genes 0 and 1!
    v_sharp[0, 0] = np.sqrt(0.45)
    v_sharp[1, 0] = np.sqrt(0.45)
    v_sharp[2:12, 0] = np.sqrt(0.10 / 10.0)
    # Remaining 11 PCs orthonormal on disjoint gene blocks
    for pc in range(1, 12):
        start = 12 + (pc - 1) * 8
        v_sharp[start : start + 8, pc] = 1.0 / np.sqrt(8.0)
    # Verify exact orthonormality V^T V = I_12
    assert float(np.max(np.abs(v_sharp.T @ v_sharp - np.eye(12)))) < 1e-12

    enc_sharp = FoldPCAEncoder(
        train_axis_genes=enc.train_axis_genes,
        train_axis_sha256=enc.train_axis_sha256,
        hvg_genes=enc.hvg_genes,
        mean=enc.mean,
        std=enc.std,
        components=v_sharp,
        explained_variance=enc.explained_variance,
        n_train_cells=enc.n_train_cells,
    )
    # Mask ONLY genes 0 and 1 -> r_cov = 98/100 = 0.98 >= 0.95, YET sigma_min = 0.10 < 0.50!
    masked_high_load = test_bag.measured_genes - {enc.hvg_genes[0], enc.hvg_genes[1]}
    bag_bad_cond = BagExpressionInput(
        cohort_id=test_bag.cohort_id,
        donor_uid=test_bag.donor_uid,
        tissue_type=test_bag.tissue_type,
        lesion_uid=test_bag.lesion_uid,
        library_uid=test_bag.library_uid,
        lineage=test_bag.lineage,
        barcodes=test_bag.barcodes,
        genes=test_bag.genes,
        matrix=test_bag.matrix,
        value_scale=test_bag.value_scale,
        measured_genes=masked_high_load,
        is_eligible=True,
    )
    tr_bad_cond = enc_sharp.transform_bag(bag_bad_cond)
    assert tr_bad_cond.r_cov == pytest.approx(0.98)
    assert tr_bad_cond.sigma_min < 0.50
    assert tr_bad_cond.gate_passed is False
    assert tr_bad_cond.abstain_reason == ABSTAIN_PCA_CONDITIONING

    # Mask 10 HVGs -> r_cov = 0.90 < 0.95 -> ABSTAIN_PCA_COVERAGE
    masked_low_cov = test_bag.measured_genes - set(enc.hvg_genes[:10])
    bag_low_cov = BagExpressionInput(
        cohort_id=test_bag.cohort_id,
        donor_uid=test_bag.donor_uid,
        tissue_type=test_bag.tissue_type,
        lesion_uid=test_bag.lesion_uid,
        library_uid=test_bag.library_uid,
        lineage=test_bag.lineage,
        barcodes=test_bag.barcodes,
        genes=test_bag.genes,
        matrix=test_bag.matrix,
        value_scale=test_bag.value_scale,
        measured_genes=masked_low_cov,
        is_eligible=True,
    )
    tr_low_cov = enc.transform_bag(bag_low_cov)
    assert tr_low_cov.r_cov == pytest.approx(0.90)
    assert tr_low_cov.gate_passed is False
    assert tr_low_cov.abstain_reason == ABSTAIN_PCA_COVERAGE

    # ------------------------------------------------------------------
    # 3. Missing-gene Ridge-CPCA exact attribution sum == s_b - beta_0
    # ------------------------------------------------------------------
    # Mask 3 low-loading HVGs (r_cov = 0.97 >= 0.95 and sigma_min >= 0.50)
    masked_mild = test_bag.measured_genes - set(enc.hvg_genes[-3:])
    bag_mild = BagExpressionInput(
        cohort_id=test_bag.cohort_id,
        donor_uid=test_bag.donor_uid,
        tissue_type=test_bag.tissue_type,
        lesion_uid=test_bag.lesion_uid,
        library_uid=test_bag.library_uid,
        lineage=test_bag.lineage,
        barcodes=test_bag.barcodes,
        genes=test_bag.genes,
        matrix=test_bag.matrix,
        value_scale=test_bag.value_scale,
        measured_genes=masked_mild,
        is_eligible=True,
    )
    tr_mild = enc.transform_bag(bag_mild, return_z_observed=True)
    assert tr_mild.gate_passed is True
    assert tr_mild.used_ridge_cpca is True
    assert tr_mild.r_cov == pytest.approx(0.97)
    assert tr_mild.sigma_min >= 0.50
    assert tr_mild.embeddings is not None

    for mname in ("MeanPool-Linear", "Paired-ABMIL", "PairedBgMIL"):
        model = build_mil_model(mname, in_dim=12, proj_dim=16, attn_dim=32, seed_tokens=("test09", mname))
        s_b, attn, phi_c = model.predict_single_bag_eval(tr_mild.embeddings)
        w_proj, beta, beta0 = model.get_linear_attribution_params()

        # Cell attribution additivity: sum_c phi_{b,c} == s_b - beta_0
        assert abs(float(np.sum(phi_c)) - (s_b - beta0)) < 1e-5

        # Exact Ridge-CPCA gene attribution: A_{k,O}^T W_proj^T beta -> sum_g attr_g == s_b - beta_0!
        gene_w, gene_attr = enc.compute_exact_gene_attribution(
            tr_mild, cell_weights=attn, w_proj=w_proj, beta=beta
        )
        assert len(gene_w) == 97 and len(gene_attr) == 97
        assert abs(sum(gene_attr.values()) - (s_b - beta0)) < 1e-5

    # Also verify ensemble-level abstention if ANY member fails gate (and exact attribution sum when passing!)
    pred_ens = fit(
        bags,
        model_name="PairedBgMIL",
        representation="PCA-32",
        gamma_grid=[HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)],
        n_hvg=100,
        n_components=12,
        n_steps=10,
    )
    assert pred_ens.is_evaluable
    res_ens_ok = pred_ens.predict_bag(bag_mild, compute_gene_attribution=True)
    assert not res_ens_ok.is_abstained
    assert res_ens_ok.gene_attributions is not None and res_ens_ok.mean_beta0 is not None
    assert abs(sum(res_ens_ok.gene_attributions.values()) - (res_ens_ok.s_bar - res_ens_ok.mean_beta0)) < 1e-4

    res_ens_abstain = pred_ens.predict_bag(bag_low_cov)
    assert res_ens_abstain.is_abstained is True
    assert res_ens_abstain.abstain_reason == ABSTAIN_PCA_COVERAGE
    assert np.isnan(res_ens_abstain.s_bar) and res_ens_abstain.y_hat_0 is None

    # ------------------------------------------------------------------
    # 4. scGPT < 8,000 vocab coverage gate AND < 0.80 effective vocab fraction gate
    # ------------------------------------------------------------------
    big_vocab_genes = [f"VGENE{i:05d}" for i in range(12000)]
    sc_enc = ScGPTDeterministicEncoder.build_synthetic_for_testing(
        big_vocab_genes,
        d_model=16,
        nhead=4,
        nlayers=1,
        min_vocab_genes=SCGPT_MIN_VOCAB_GENES,       # 8000
        min_vocab_fraction=SCGPT_MIN_VOCAB_FRACTION,  # 0.80
    )
    assert sc_enc.min_vocab_genes == 8000 and sc_enc.min_vocab_fraction == 0.80

    # Case 4A: 7,999 measured out of 8,000 fold vocab (frac=0.9999 >= 0.80, BUT count < 8,000 -> ABSTAIN!)
    fold_8000 = big_vocab_genes[:8000]
    ok_a, reason_a, n_a, eff_a, frac_a = sc_enc.check_vocab_coverage_gate(
        frozenset(fold_8000[:7999]), fold_8000
    )
    assert ok_a is False and reason_a == ABSTAIN_SCGPT_VOCAB_COVERAGE and n_a == 7999 and eff_a == 8000

    # Case 4B: 9,000 measured out of 12,000 fold vocab (count >= 8,000, BUT frac=0.75 < 0.80 -> ABSTAIN!)
    ok_b, reason_b, n_b, eff_b, frac_b = sc_enc.check_vocab_coverage_gate(
        frozenset(big_vocab_genes[:9000]), big_vocab_genes
    )
    assert ok_b is False and reason_b == ABSTAIN_SCGPT_VOCAB_COVERAGE and n_b == 9000 and frac_b == pytest.approx(0.75)

    # Case 4C: 10,000 measured out of 12,000 fold vocab (count >= 8,000 AND frac=0.833 >= 0.80 -> PASS!)
    ok_c, reason_c, n_c, eff_c, frac_c = sc_enc.check_vocab_coverage_gate(
        frozenset(big_vocab_genes[:10000]), big_vocab_genes
    )
    assert ok_c is True and reason_c is None and n_c == 10000 and frac_c >= 0.80

    # Verify LazyMmapEmbeddingCache deduplicates identical (train_axis_k_sha, representation_spec_sha)
    mini_genes = [f"GENE{i:03d}" for i in range(60)]
    mini_sc = ScGPTDeterministicEncoder.build_synthetic_for_testing(
        mini_genes, d_model=16, nhead=4, nlayers=1, min_vocab_genes=20, min_vocab_fraction=0.80, max_gene_tokens=40
    )
    cache = LazyMmapEmbeddingCache(tmp_path / "mmap_dedup", stage="M4_TIER0_TIER1")
    ax_sha = "d" * 64
    out1 = cache.get_or_encode_scgpt_bags(bags[:2], encoder=mini_sc, train_axis_genes=mini_genes, train_axis_k_sha=ax_sha)
    assert all(not e.cache_hit and e.gate_passed for e in out1.values())
    out2 = cache.get_or_encode_scgpt_bags(bags[:2], encoder=mini_sc, train_axis_genes=mini_genes, train_axis_k_sha=ax_sha)
    assert all(e.cache_hit and e.gate_passed for e in out2.values())
    for k in out1:
        assert np.array_equal(out1[k].embeddings, out2[k].embeddings)
    # Exactly ONE store directory & ONE embeddings.npy created for the shared axis!
    npy_files = list((tmp_path / "mmap_dedup").rglob("embeddings.npy"))
    assert len(npy_files) == 1

    # ------------------------------------------------------------------
    # 5. P1 contract regressions:
    #    - BagExpressionInput immutability (no in-place CSR corruption)
    #    - LazyMmapEmbeddingCache trailing unindexed row reconciliation
    #    - PredictorT.predict_bag abstains on is_eligible=False + exports beta0 for scGPT
    #    - Strict FoldPCAEncoder dim guard (raises without allow_dim_reduction=True)
    #    - Strict inner_splits partition validation (rejects duplicate/incomplete splits)
    #    - PairedMLP exact cell contribution conservation (sum(phi) == s_b - fc2.bias)
    # ------------------------------------------------------------------
    with pytest.raises(ValueError):
        bags[0].matrix.data[0] = 999.0

    # Deep-copy CSR isolation: caller keeping a writable alias passed via csr_matrix(..., copy=False)
    # CANNOT mutate the bag or cause a stale cache hit!
    alias_data = bags[0].matrix.data.astype(np.float64, copy=True)
    alias_indices = bags[0].matrix.indices.copy()
    alias_indptr = bags[0].matrix.indptr.copy()
    alias_csr = sp.csr_matrix((alias_data, alias_indices, alias_indptr), shape=bags[0].matrix.shape, copy=False)
    bag_alias = BagExpressionInput(
        cohort_id=bags[0].cohort_id,
        donor_uid=bags[0].donor_uid,
        tissue_type=bags[0].tissue_type,
        lesion_uid=bags[0].lesion_uid,
        library_uid=bags[0].library_uid + "_alias",
        lineage=bags[0].lineage,
        barcodes=bags[0].barcodes,
        genes=bags[0].genes,
        matrix=alias_csr,
        value_scale=bags[0].value_scale,
        measured_genes=bags[0].measured_genes,
        is_eligible=True,
    )
    sha_before = bag_alias.content_sha256()
    alias_data[0] += 777.0  # mutate caller-owned array!
    assert bag_alias.content_sha256() == sha_before
    assert float(bag_alias.matrix.data[0]) != float(alias_data[0])

    # Simulate interrupted write leaving trailing unindexed rows in embeddings.npy:
    # 1) Hit-only reopen (missing_bags == []) MUST reconcile physical rows immediately!
    npy_p = npy_files[0]
    orig_arr = np.load(npy_p)
    bloated_hit = np.concatenate([orig_arr, np.zeros((16, orig_arr.shape[1]), dtype=np.float32)], axis=0)
    np.save(npy_p, bloated_hit)
    cache._mmap_handles.clear()
    out_hit_reopen = cache.get_or_encode_scgpt_bags(bags[:2], encoder=mini_sc, train_axis_genes=mini_genes, train_axis_k_sha=ax_sha)
    assert all(e.cache_hit and e.gate_passed for e in out_hit_reopen.values())
    assert int(np.load(npy_p).shape[0]) == sum(b.n_cells for b in bags[:2])

    # 2) Append after bloat also reconciles cleanly
    bloated = np.concatenate([np.load(npy_p), np.zeros((16, orig_arr.shape[1]), dtype=np.float32)], axis=0)
    np.save(npy_p, bloated)
    cache._mmap_handles.clear()
    out3 = cache.get_or_encode_scgpt_bags(bags[2:3], encoder=mini_sc, train_axis_genes=mini_genes, train_axis_k_sha=ax_sha)
    assert out3[bags[2].bag_key].gate_passed and not out3[bags[2].bag_key].cache_hit
    reconciled_arr = np.load(npy_p)
    expected_rows = sum(b.n_cells for b in bags[:3])
    assert int(reconciled_arr.shape[0]) == expected_rows, (
        f"Expected reconciled mmap rows {expected_rows}, got {reconciled_arr.shape[0]}"
    )

    # Ineligible bag MUST abstain immediately
    inelig_bag = BagExpressionInput(
        cohort_id=test_bag.cohort_id,
        donor_uid=test_bag.donor_uid,
        tissue_type=test_bag.tissue_type,
        lesion_uid=test_bag.lesion_uid,
        library_uid=test_bag.library_uid,
        lineage=test_bag.lineage,
        barcodes=test_bag.barcodes[:1],
        genes=test_bag.genes,
        matrix=test_bag.matrix[:1, :].tocsr(),
        value_scale=test_bag.value_scale,
        measured_genes=test_bag.measured_genes,
        is_eligible=False,
        bag_status="ABSTAIN_LOW_CELL_COUNT",
    )
    res_inelig = pred_ens.predict_bag(inelig_bag)
    assert res_inelig.is_abstained is True
    assert res_inelig.abstain_reason == "ABSTAIN_LOW_CELL_COUNT"

    # Explicit PCA dim guard rejects silent shrinking unless allow_dim_reduction=True
    with pytest.raises(ValueError, match="allow_dim_reduction"):
        FoldPCAEncoder.fit(bags, n_hvg=512, n_components=32)
    enc_shrunk = FoldPCAEncoder.fit(bags, n_hvg=512, n_components=32, allow_dim_reduction=True)
    assert enc_shrunk.n_hvg == 120 and enc_shrunk.n_components == 32

    # Strict inner_splits validation rejects repeated validation donors
    donors_all = sorted({b.donor_uid for b in bags})
    bad_splits = [([d for d in donors_all if d != donors_all[0]], [donors_all[0]]) for _ in range(5)]
    with pytest.raises(ValueError, match="pairwise disjoint"):
        fit(bags, model_name="PairedBgMIL", representation="PCA-32", inner_splits=bad_splits, n_hvg=100, n_components=12, n_steps=5)

    # PairedMLP exact cell contribution conservation (sum(phi_c) == s_b - fc2.bias)
    mlp = build_mil_model("PairedMLP", in_dim=12, proj_dim=16, attn_dim=32, seed_tokens=("test09", "PairedMLP"))
    s_mlp, _, phi_mlp = mlp.predict_single_bag_eval(tr_full.embeddings)
    b0_mlp = mlp.get_intercept_beta0()
    assert abs(float(np.sum(phi_mlp)) - (s_mlp - b0_mlp)) < 1e-5

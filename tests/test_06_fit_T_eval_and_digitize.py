"""Test 6 (M4_TIER0_TIER1): derive_seed32 sklearn NMF, model.eval() Dropout disable, unified fit(T), dual-class guard, deterministic _digitize()."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from sklearn.decomposition import NMF

from crlm_v2.encoders.fold_pca import BagExpressionInput
from crlm_v2.encoders.scgpt_deterministic import (
    ScGPTDeterministicEncoder,
    compute_scgpt_12tuple_cache_id,
    deterministic_digitize,
    deterministic_truncate_genes,
)
from crlm_v2.infra.determinism import (
    SEED32_MAX,
    configure_deterministic_fp32,
    derive_seed32,
    derive_seed64,
    enforce_eval_inference_mode,
    make_numpy_rng,
)
from crlm_v2.models.fit_operator import (
    MODEL_STATUS_DEGENERATE,
    HyperparamGamma,
    fit,
    fit_predictor,
)
from crlm_v2.models.paired_bg_mil import ALL_MIL_MODEL_NAMES, build_mil_model


def _make_bag(
    donor_uid: str,
    tissue_type: str,
    genes: list[str],
    rng: np.random.Generator,
    n_cells: int = 12,
    cohort_id: str = "SYNTH",
) -> BagExpressionInput:
    mat = rng.poisson(lam=3.0, size=(n_cells, len(genes))).astype(np.int32)
    if tissue_type == "LM":
        mat[:, :5] += 5
    bcs = np.asarray([f"{donor_uid}_{tissue_type}_{i}" for i in range(n_cells)], dtype=object)
    return BagExpressionInput(
        cohort_id=cohort_id,
        donor_uid=donor_uid,
        tissue_type=tissue_type,
        lesion_uid=f"{donor_uid}::{tissue_type}::L1",
        library_uid=f"{donor_uid}::{tissue_type}::LIB1",
        lineage="T_NK",
        barcodes=bcs,
        genes=np.asarray(genes, dtype=object),
        matrix=sp.csr_matrix(mat),
        value_scale="raw_counts",
        measured_genes=frozenset(genes),
        is_eligible=True,
    )


def test_fit_T_seed32_64_model_eval_and_dual_class_guard() -> None:
    """Canonical Test 6: seed32/64 bounds + sklearn NMF, model.eval() Dropout disable, unified fit(T), dual-class guard, deterministic _digitize."""
    configure_deterministic_fp32()

    # 1. derive_seed32() <= 2**32 - 1 compatible directly with sklearn NMF (while derive_seed64 exceeds 2**32 - 1)
    found_gt_32 = False
    rng_data = make_numpy_rng("test_06_nmf_data")
    x_pos = np.abs(rng_data.standard_normal((24, 10))) + 0.25
    for idx in range(50):
        s64 = derive_seed64("nmf_run", "Myeloid", idx)
        s32 = derive_seed32("nmf_run", "Myeloid", idx)
        assert 0 <= s32 <= SEED32_MAX
        if s64 > SEED32_MAX:
            found_gt_32 = True
    assert found_gt_32, "Expected derive_seed64 to produce > 2**32-1 values in 50 draws"

    seed_nmf = derive_seed32("nmf_run", "Myeloid", 3)
    w1 = NMF(n_components=3, init="random", random_state=seed_nmf, max_iter=300).fit_transform(x_pos)
    w2 = NMF(n_components=3, init="random", random_state=seed_nmf, max_iter=300).fit_transform(x_pos)
    assert np.array_equal(w1, w2)

    # 2. model.eval() disables Dropout on BOTH PairedBgMIL (and all dropout MIL models) AND ScGPTWholeHumanModel
    x_bag = torch.from_numpy(rng_data.standard_normal((20, 32)).astype(np.float32))
    for mname in ("Linear-ABMIL", "Gated-ABMIL", "PairedMLP", "Paired-ABMIL", "PairedBgMIL", "PairedBgMIL-PanImmune"):
        m = build_mil_model(mname, in_dim=32, dropout=0.45, seed_tokens=("test06", mname))
        # In train() mode, Dropout is genuinely active -> repeated passes differ!
        m.train()
        with torch.no_grad():
            s_tr_1, _, _ = m.forward_single_bag(x_bag)
            s_tr_2, _, _ = m.forward_single_bag(x_bag)
            # Check multiple trials to avoid lucky identical Bernoulli mask
            diffs_train = [abs(float(m.forward_single_bag(x_bag)[0].item() - s_tr_1.item())) for _ in range(5)]
        assert max(diffs_train) > 0.0, f"{mname} Dropout was not active in train() mode!"

        # In eval() + inference_mode(), repeated calls AND permuted cell order are bitwise / exact invariant!
        s_ev_1, a_ev_1, c_ev_1 = m.predict_single_bag_eval(x_bag)
        s_ev_2, a_ev_2, c_ev_2 = m.predict_single_bag_eval(x_bag)
        assert not m.training
        assert s_ev_1 == s_ev_2
        assert np.array_equal(a_ev_1, a_ev_2)
        assert np.array_equal(c_ev_1, c_ev_2)

    # Verify scGPT Dropout is active in train() and strictly disabled in eval() + inference_mode()
    genes_sc = [f"G{i:03d}" for i in range(60)]
    sc_enc = ScGPTDeterministicEncoder.build_synthetic_for_testing(
        genes_sc, d_model=16, nhead=4, nlayers=2, dropout=0.45, min_vocab_genes=20, max_gene_tokens=40
    )
    seq_g = [np.asarray([sc_enc.cls_token_id, 0, 1, 2, 3, 4, 5], dtype=np.int64)]
    seq_v = [np.asarray([sc_enc.pad_value, 5.0, 12.0, 20.0, 31.0, 42.0, 50.0], dtype=np.float32)]
    sc_enc.model.train()
    g_t = torch.from_numpy(seq_g[0]).unsqueeze(0)
    v_t = torch.from_numpy(seq_v[0]).unsqueeze(0)
    with torch.no_grad():
        tr_out_1 = sc_enc.model(g_t, v_t)
        tr_out_2 = sc_enc.model(g_t, v_t)
    assert float(torch.max(torch.abs(tr_out_1 - tr_out_2)).item()) > 0.0, "scGPT Dropout was not active in train()!"

    # encode_sequences MUST enforce model.eval() + requires_grad_(False) + inference_mode()
    ev_out_1 = sc_enc.encode_sequences(seq_g, seq_v)
    ev_out_2 = sc_enc.encode_sequences(seq_g, seq_v)
    assert not sc_enc.model.training
    assert all(not p.requires_grad for p in sc_enc.model.parameters())
    assert np.array_equal(ev_out_1, ev_out_2)

    # 3. Unified fit(T) shared identically by M4 and M5
    assert fit is fit_predictor
    assert len(ALL_MIL_MODEL_NAMES) == 7

    # 4. Per-inner-fold & merged OOF dual-class hard guard (`MODEL_NE_DEGENERATE_INNER_OR_OOF`)
    genes_40 = [f"GENE{i:03d}" for i in range(40)]
    # Case A: 5 donors, ALL have PT, ONLY donor D0 has LM -> the inner fold holding out D0 has 0 LM in T_k!
    degen_bags: List[BagExpressionInput] = []
    for i in range(5):
        degen_bags.append(_make_bag(f"SYNTH::D{i}", "PT", genes_40, rng_data))
    degen_bags.append(_make_bag("SYNTH::D0", "LM", genes_40, rng_data))
    explicit_5 = [([f"SYNTH::D{j}" for j in range(5) if j != k], [f"SYNTH::D{k}"]) for k in range(5)]
    res_degen_inner = fit(
        degen_bags,
        model_name="PairedBgMIL",
        representation="PCA-32",
        inner_splits=explicit_5,
        gamma_grid=[HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)],
        n_hvg=30,
        n_components=8,
        n_steps=5,
    )
    assert res_degen_inner.status == MODEL_STATUS_DEGENERATE
    assert res_degen_inner.is_evaluable is False
    assert res_degen_inner.dual_class_report["dual_class_ok"] is False

    # Case B: Single-class OOF (all donors PT only)
    pt_only_bags = [_make_bag(f"SYNTH::P{i}", "PT", genes_40, rng_data) for i in range(5)]
    res_pt_only = fit(
        pt_only_bags,
        model_name="MeanPool-Linear",
        representation="PCA-32",
        gamma_grid=[HyperparamGamma(0.0, 0.0, 0.0, 0.0, 1e-3)],
        n_hvg=30,
        n_components=8,
        n_steps=5,
    )
    assert res_pt_only.status == MODEL_STATUS_DEGENERATE
    assert res_pt_only.dual_class_report["oof_dual_class_ok"] is False

    # 5. Deterministic _digitize() & truncation: bitwise invariant across repeats, constant ties, & cell shuffling!
    axis_sha = "a" * 64
    vals_tied = np.asarray([1.0, 1.0, 1.0, 2.5, 2.5, 4.0, 4.0, 4.0], dtype=np.float64)
    d1, seed_d1 = deterministic_digitize(
        vals_tied, cohort_id="GSE245552", library_uid="LIB1", barcode="BC_001", train_axis_k_sha=axis_sha
    )
    d2, seed_d2 = deterministic_digitize(
        vals_tied, cohort_id="GSE245552", library_uid="LIB1", barcode="BC_001", train_axis_k_sha=axis_sha
    )
    assert seed_d1 == seed_d2
    assert np.array_equal(d1, d2)
    assert int(d1.min()) >= 1 and int(d1.max()) <= 50

    # Constant all-equal vector still stays strictly in [1, 50]
    vals_const = np.full(30, 3.14159, dtype=np.float64)
    dc, _ = deterministic_digitize(
        vals_const, cohort_id="GSE245552", library_uid="LIB1", barcode="BC_CONST", train_axis_k_sha=axis_sha
    )
    assert int(dc.min()) >= 1 and int(dc.max()) <= 50

    # Different barcode OR different train_axis_k_sha produces distinct seed streams
    _, seed_diff_bc = deterministic_digitize(
        vals_tied, cohort_id="GSE245552", library_uid="LIB1", barcode="BC_002", train_axis_k_sha=axis_sha
    )
    _, seed_diff_ax = deterministic_digitize(
        vals_tied, cohort_id="GSE245552", library_uid="LIB1", barcode="BC_001", train_axis_k_sha="b" * 64
    )
    assert seed_diff_bc != seed_d1 and seed_diff_ax != seed_d1

    # Batch/cell permutation invariance of tokenize_bag + encode_bag (eval mode!)
    bag_a = _make_bag("SYNTH::SHUF", "LM", genes_sc, rng_data, n_cells=10)
    perm = rng_data.permutation(10)
    bag_a_perm = BagExpressionInput(
        cohort_id=bag_a.cohort_id,
        donor_uid=bag_a.donor_uid,
        tissue_type=bag_a.tissue_type,
        lesion_uid=bag_a.lesion_uid,
        library_uid=bag_a.library_uid,
        lineage=bag_a.lineage,
        barcodes=bag_a.barcodes[perm],
        genes=bag_a.genes,
        matrix=bag_a.matrix[perm, :].tocsr(),
        value_scale=bag_a.value_scale,
        measured_genes=bag_a.measured_genes,
        is_eligible=True,
    )
    res_orig = sc_enc.encode_bag(bag_a, train_axis_genes=genes_sc, train_axis_k_sha=axis_sha, batch_size=10, sort_by_length=False)
    res_bs3 = sc_enc.encode_bag(bag_a, train_axis_genes=genes_sc, train_axis_k_sha=axis_sha, batch_size=3, sort_by_length=True)
    res_perm = sc_enc.encode_bag(bag_a_perm, train_axis_genes=genes_sc, train_axis_k_sha=axis_sha, batch_size=10, sort_by_length=False)
    assert res_orig.gate_passed and res_bs3.gate_passed and res_perm.gate_passed
    assert res_orig.embeddings is not None and res_bs3.embeddings is not None and res_perm.embeddings is not None
    assert res_orig.cell_cache_keys is not None and res_perm.cell_cache_keys is not None
    # Exact 0.0 bitwise invariance on CPU across BOTH batch-size changes AND cell permutations!
    assert float(np.max(np.abs(res_orig.embeddings - res_bs3.embeddings))) == 0.0
    for idx_new, idx_old in enumerate(perm):
        assert res_perm.cell_cache_keys[idx_new] == res_orig.cell_cache_keys[int(idx_old)]
        assert float(np.max(np.abs(res_perm.embeddings[idx_new] - res_orig.embeddings[int(idx_old)]))) == 0.0

    # Deterministic >1199 truncation + 12-tuple sensitivity
    g_long = np.arange(1500, dtype=np.int64)
    v_long = np.full(1500, 10, dtype=np.int64)
    tg1, tv1, ts1 = deterministic_truncate_genes(
        g_long, v_long, cohort_id="C", library_uid="L", barcode="B", train_axis_k_sha=axis_sha
    )
    tg2, tv2, ts2 = deterministic_truncate_genes(
        g_long, v_long, cohort_id="C", library_uid="L", barcode="B", train_axis_k_sha=axis_sha
    )
    assert len(tg1) == 1199 and ts1 == ts2 and np.array_equal(tg1, tg2) and np.array_equal(tv1, tv2)

    k1, tup1 = compute_scgpt_12tuple_cache_id(
        ckpt_sha="c1",
        vocab_sha="v1",
        train_gene_axis_k_sha="a1",
        digitize_cell_seed=11,
        truncate_seed=22,
        cell_expr_sha="e1",
    )
    k2, _ = compute_scgpt_12tuple_cache_id(
        ckpt_sha="c1",
        vocab_sha="v1",
        train_gene_axis_k_sha="a2",
        digitize_cell_seed=11,
        truncate_seed=22,
        cell_expr_sha="e1",
    )
    assert len(tup1) == 12 and k1 != k2

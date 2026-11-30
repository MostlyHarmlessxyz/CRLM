"""Test 7 (M4_TIER0_TIER1): Dev245_5Fold all 25 inner folds zero NaN + unpaired cohort shift active when Pt18 held out."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pytest
import torch

from crlm_v2.encoders.fold_pca import load_lineage_bags_from_m1_m2
from crlm_v2.infra.firewall import guarded_open
from crlm_v2.models.fit_operator import (
    BagMeta,
    HyperparamGamma,
    compute_paired_bg_mil_losses,
    fit,
)
from crlm_v2.models.paired_bg_mil import build_mil_model
from crlm_v2.splits.donor_splitter import PT18_DONOR_UID


def test_pt18_holdout_zero_safe_and_cohort_term_active(repo_root: Path) -> None:
    """Canonical Test 7: Dev245_5Fold all 25 inner folds zero NaN; unpaired C_norm activates when Pt18 held out."""
    splits_path = repo_root / "artifacts" / "m1" / "donor_splits.json"
    with guarded_open(splits_path, "rb", stage="M4_TIER0_TIER1", repo_root=repo_root) as fh:
        splits = json.loads(fh.read().decode("utf-8"))

    dev245 = splits["protocols"]["Dev245_5Fold"]
    pt18_outer_fold = int(dev245["pt18_outer_fold"])
    donors_245 = list(dev245["donors"])

    gamma = HyperparamGamma(0.50, 0.50, 0.50, 0.25, 1e-3)

    # Check ALL 25 inner folds across BOTH T_NK and Myeloid on REAL M1/M2 Dev245 eligible bags!
    for lineage in ("T_NK", "Myeloid"):
        bags, _ = load_lineage_bags_from_m1_m2(
            repo_root,
            lineage=lineage,
            donor_uids=donors_245,
            eligible_only=True,
            stage="M4_TIER0_TIER1",
        )
        assert len(bags) > 0

        checked_inner_folds = 0
        observed_pt18_heldout_c_norm_active = False
        observed_empty_nl_zero_safe = False

        for outer_entry in dev245["outer_folds"]:
            f_idx = int(outer_entry["outer_fold"])
            for inner_entry in outer_entry["inner_folds"]:
                tr_set = set(inner_entry["train_donors"])
                tr_bags = [b for b in bags if b.donor_uid in tr_set]
                metas = [
                    BagMeta(
                        bag_key=b.bag_key,
                        cohort_id=b.cohort_id,
                        donor_uid=b.donor_uid,
                        tissue_type=b.tissue_type,
                        lesion_uid=b.lesion_uid,
                        library_uid=b.library_uid,
                        lineage=b.lineage,
                    )
                    for b in tr_bags
                ]

                # Distinct logits by tissue so NL != NC whenever both exist
                init_vals = []
                for m in metas:
                    if m.tissue_type == "LM":
                        init_vals.append(0.4)
                    elif m.tissue_type == "PT":
                        init_vals.append(-0.3)
                    elif m.tissue_type == "NL":
                        init_vals.append(0.6)
                    else:
                        init_vals.append(-0.2)

                logits = torch.tensor(init_vals, dtype=torch.float32, requires_grad=True)
                ent = torch.full((len(metas),), 0.1, dtype=torch.float32)
                loss, diag = compute_paired_bg_mil_losses(
                    logits, metas, gamma=gamma, entropy_penalties=ent, use_entropy=True
                )
                assert torch.isfinite(loss), f"NaN/Inf loss on {lineage} outer={f_idx} inner={inner_entry['inner_fold']}"
                loss.backward()
                assert logits.grad is not None and torch.all(torch.isfinite(logits.grad)), (
                    f"NaN/Inf gradient on {lineage} outer={f_idx} inner={inner_entry['inner_fold']}"
                )

                # Verify all diagnostic scalars are finite
                for k_diag in (
                    "L_cls",
                    "L_pair",
                    "L_bg_shift",
                    "L_bg_shift_paired",
                    "L_bg_shift_cohort",
                    "L_bg_hinge",
                    "L_bg_excess",
                    "R_ent",
                    "L_total",
                ):
                    assert np.isfinite(diag[k_diag]), f"Non-finite {k_diag} in {lineage} outer={f_idx}"

                if PT18_DONOR_UID not in tr_set:
                    assert diag["n_P_norm"] == 0 and diag["n_Q"] == 0
                    assert diag["L_bg_shift_paired"] == 0.0
                    assert diag["L_bg_excess"] == 0.0
                    if diag["n_D_NC"] > 0 and diag["n_D_NL"] > 0:
                        # Unpaired cohort-level normal shift term MUST activate!
                        assert diag["n_C_norm"] == 1
                        assert diag["L_bg_shift_cohort"] > 0.5
                        assert abs(diag["L_bg_shift"] - diag["L_bg_shift_cohort"]) < 1e-6
                        # Verify non-zero gradient flows exclusively through C_norm when only lambda_shift > 0!
                        logits_shift_only = torch.tensor(init_vals, dtype=torch.float32, requires_grad=True)
                        loss_so, diag_so = compute_paired_bg_mil_losses(
                            logits_shift_only,
                            metas,
                            gamma=HyperparamGamma(0.0, 1.0, 0.0, 0.0, 0.0),
                            use_entropy=False,
                        )
                        # Isolate L_bg_shift contribution by checking normal indices' gradient
                        loss_so.backward()
                        nl_idx = [i for i, m in enumerate(metas) if m.tissue_type == "NL"]
                        nc_idx = [i for i, m in enumerate(metas) if m.tissue_type == "NC"]
                        assert float(torch.max(torch.abs(logits_shift_only.grad[nl_idx])).item()) > 0.0
                        assert float(torch.max(torch.abs(logits_shift_only.grad[nc_idx])).item()) > 0.0
                        observed_pt18_heldout_c_norm_active = True
                    else:
                        # Both Pt18 and Pt16 absent -> n_D_NL == 0 -> C_norm empty, zero-safe!
                        assert diag["n_C_norm"] == 0
                        assert diag["L_bg_shift"] == 0.0
                        observed_empty_nl_zero_safe = True

                checked_inner_folds += 1

        assert checked_inner_folds == 25
        assert observed_pt18_heldout_c_norm_active, f"Unpaired C_norm never activated on Pt18 holdout in {lineage}!"
        assert observed_empty_nl_zero_safe, f"Expected >=1 inner fold with empty D_NL to test zero-safe C_norm in {lineage}!"

    # End-to-end fit(T) on the Dev245 outer fold holding out Pt18 (Myeloid): zero NaN, valid PredictorT!
    pt18_outer = dev245["outer_folds"][pt18_outer_fold]
    assert pt18_outer["pt18_role"] == "outer_test"
    mye_train_bags, _ = load_lineage_bags_from_m1_m2(
        repo_root,
        lineage="Myeloid",
        donor_uids=pt18_outer["train_donors"],
        eligible_only=True,
        stage="M4_TIER0_TIER1",
    )
    assert all(b.donor_uid != PT18_DONOR_UID for b in mye_train_bags)
    inner_splits = [(f["train_donors"], f["val_donors"]) for f in pt18_outer["inner_folds"]]

    pred = fit(
        mye_train_bags,
        model_name="PairedBgMIL",
        representation="PCA-32",
        inner_splits=inner_splits,
        gamma_grid=[gamma],
        n_hvg=512,
        n_components=32,
        n_steps=25,
    )
    assert pred.is_evaluable
    assert len(pred.members) == 5
    for mem in pred.members:
        assert np.isfinite(mem.final_train_diag["L_total"])
        for p in mem.model.parameters():
            assert torch.all(torch.isfinite(p))

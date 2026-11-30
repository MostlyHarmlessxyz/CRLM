"""Test 3 (M4_TIER0_TIER1): LOCO fit(T) completes cleanly with cold cache and unreadable/absent target cohort."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from crlm_v2.encoders.fold_pca import load_lineage_bags_from_m1_m2
from crlm_v2.encoders.lazy_mmap_cache import LazyMmapEmbeddingCache
from crlm_v2.encoders.scgpt_deterministic import ScGPTDeterministicEncoder
from crlm_v2.infra.firewall import guarded_open
from crlm_v2.models.fit_operator import HyperparamGamma, fit


def _make_isolated_loco_mirror(
    repo_root: Path,
    mirror_root: Path,
    *,
    train_cohort: str,
    target_cohort: str,
) -> Path:
    """Create a lightweight symlinked repo mirror where target cohort bundles are unreadable (chmod 000)."""
    (mirror_root / "artifacts" / "m1" / "libraries").mkdir(parents=True, exist_ok=True)
    (mirror_root / "artifacts" / "m2" / "bags").mkdir(parents=True, exist_ok=True)
    (mirror_root / "artifacts" / "audit_logs").mkdir(parents=True, exist_ok=True)

    # Link donor_splits.json and lineage_bags_index.parquet
    os.symlink(
        repo_root / "artifacts" / "m1" / "donor_splits.json",
        mirror_root / "artifacts" / "m1" / "donor_splits.json",
    )
    os.symlink(
        repo_root / "artifacts" / "m2" / "lineage_bags_index.parquet",
        mirror_root / "artifacts" / "m2" / "lineage_bags_index.parquet",
    )

    df = pd.read_parquet(repo_root / "artifacts" / "m2" / "lineage_bags_index.parquet")
    for slug in sorted(df["library_slug"].unique()):
        src_lib_dir = repo_root / "artifacts" / "m1" / "libraries" / slug
        dst_lib_dir = mirror_root / "artifacts" / "m1" / "libraries" / slug
        src_fates = repo_root / "artifacts" / "m2" / "bags" / f"{slug}_gate_fates.parquet"
        dst_fates = mirror_root / "artifacts" / "m2" / "bags" / f"{slug}_gate_fates.parquet"

        if slug.startswith(train_cohort):
            os.symlink(src_lib_dir, dst_lib_dir)
            os.symlink(src_fates, dst_fates)
        else:
            # Target cohort: create an inaccessible dummy directory/file (mode 0o000) so any touch fails loudly!
            assert slug.startswith(target_cohort)
            dst_lib_dir.mkdir(parents=True, exist_ok=True)
            (dst_lib_dir / "library_meta.json").write_text("UNREADABLE_TARGET\n", encoding="utf-8")
            dst_fates.write_text("UNREADABLE_TARGET\n", encoding="utf-8")
            if os.geteuid() != 0:
                os.chmod(dst_lib_dir / "library_meta.json", 0o000)
                os.chmod(dst_lib_dir, 0o000)
                os.chmod(dst_fates, 0o000)

    return mirror_root


def _restore_mirror_perms(mirror_root: Path) -> None:
    if os.geteuid() == 0:
        return
    for p in sorted(mirror_root.rglob("*")):
        if not p.is_symlink():
            try:
                os.chmod(p, stat.S_IRWXU if p.is_dir() else (stat.S_IRUSR | stat.S_IWUSR))
            except OSError:
                pass


def test_loco_cold_cache_without_target_files(repo_root: Path, tmp_path: Path) -> None:
    """Canonical Test 3: LOCO fit(T) finishes cleanly with cold cache and unreadable target cohort files."""
    splits_path = repo_root / "artifacts" / "m1" / "donor_splits.json"
    with guarded_open(splits_path, "rb", stage="M4_TIER0_TIER1", repo_root=repo_root) as fh:
        splits = json.loads(fh.read().decode("utf-8"))

    protocols_to_test = [
        ("LOCO_245_to_164", "GSE245552", "GSE164522"),
        ("LOCO_164_to_245", "GSE164522", "GSE245552"),
    ]
    fast_grid = [HyperparamGamma(0.25, 0.25, 0.25, 0.0, 1e-3)]

    for proto_name, train_cohort, target_cohort in protocols_to_test:
        mirror_root = tmp_path / f"mirror_{proto_name}"
        _make_isolated_loco_mirror(
            repo_root,
            mirror_root,
            train_cohort=train_cohort,
            target_cohort=target_cohort,
        )
        try:
            proto = splits["protocols"][proto_name]
            train_donors = list(proto["train_donors"])
            inner_splits = [(f["train_donors"], f["val_donors"]) for f in proto["inner_folds"]]

            # Load ONLY train cohort Myeloid bags from mirror (target cohort is chmod 000!)
            train_bags, accessed = load_lineage_bags_from_m1_m2(
                mirror_root,
                lineage="Myeloid",
                donor_uids=train_donors,
                eligible_only=True,
                stage="M4_TIER0_TIER1",
            )
            assert len(train_bags) > 0
            assert all(b.cohort_id == train_cohort for b in train_bags)
            assert not any(target_cohort in str(p) for p in accessed)

            # 1) PCA-32 LOCO fit(T)
            pred_pca = fit(
                train_bags,
                model_name="PairedBgMIL",
                representation="PCA-32",
                inner_splits=inner_splits,
                gamma_grid=fast_grid,
                n_hvg=512,
                n_components=32,
                n_steps=20,
            )
            assert pred_pca.is_evaluable
            assert len(pred_pca.members) == 5
            assert pred_pca.platt is not None
            assert np.isfinite(pred_pca.platt.a) and np.isfinite(pred_pca.platt.c)
            assert np.isfinite(pred_pca.tau_raw_sens75)

            # 2) Cold-cache scGPT LOCO fit(T) using an empty cache directory and zero target reads
            cold_cache_dir = tmp_path / f"cold_cache_{proto_name}"
            assert not cold_cache_dir.exists()
            cold_cache = LazyMmapEmbeddingCache(cold_cache_dir, stage="M4_TIER0_TIER1", repo_root=mirror_root)
            sample_axis_genes = sorted(train_bags[0].measured_genes)[:200]
            synth_enc = ScGPTDeterministicEncoder.build_synthetic_for_testing(
                sample_axis_genes,
                d_model=16,
                nhead=4,
                nlayers=1,
                dropout=0.2,
                min_vocab_genes=50,
                min_vocab_fraction=0.80,
                max_gene_tokens=32,
            )
            # Subsample each bag to 20 cells for fast cold-cache scGPT test on real M1/M2 matrices
            compact_bags = []
            for b in train_bags:
                take = min(20, b.n_cells)
                compact_bags.append(
                    type(b)(
                        cohort_id=b.cohort_id,
                        donor_uid=b.donor_uid,
                        tissue_type=b.tissue_type,
                        lesion_uid=b.lesion_uid,
                        library_uid=b.library_uid,
                        lineage=b.lineage,
                        barcodes=b.barcodes[:take],
                        genes=b.genes,
                        matrix=b.matrix[:take, :].tocsr(),
                        value_scale=b.value_scale,
                        measured_genes=b.measured_genes,
                        is_eligible=True,
                    )
                )
            pred_scgpt = fit(
                compact_bags,
                model_name="PairedBgMIL",
                representation="scGPT-16",
                inner_splits=inner_splits,
                gamma_grid=fast_grid,
                scgpt_encoder=synth_enc,
                mmap_cache=cold_cache,
                n_steps=15,
            )
            assert pred_scgpt.is_evaluable
            assert len(pred_scgpt.members) == 5
            assert cold_cache.stats["misses"] > 0
            # Subsequent inner folds sharing the exact same train_axis_k_sha MUST hit mmap cache!
            assert cold_cache.stats["hits"] > 0

            # 3) Production Tier-1 runner LOCO isolation check (P0 #1 & P0 #2):
            #    With evaluation ENABLED (fit_only=False) across MULTIPLE lineages on the chmod-000 target mirror,
            #    Phase A MUST complete ALL fits across ALL lineages with ZERO target-cohort touches BEFORE
            #    Phase B raises PermissionError on the very first target load!
            import importlib.util

            tier1_spec = importlib.util.spec_from_file_location(
                "m4_tier1_runner_test03", repo_root / "scripts" / "m4_tier1_core_models.py"
            )
            assert tier1_spec is not None and tier1_spec.loader is not None
            tier1_mod = importlib.util.module_from_spec(tier1_spec)
            tier1_spec.loader.exec_module(tier1_mod)

            phase_a_events: List[Tuple[str, int, List[str]]] = []

            def _record_phase_a(proto_s: str, n_fits: int, acc_paths: List[str]) -> None:
                phase_a_events.append((proto_s, n_fits, list(acc_paths)))

            prod_inputs: set[Path] = set()
            if os.geteuid() != 0:
                with pytest.raises(PermissionError):
                    tier1_mod._execute_tier1_protocols(
                        mirror_root,
                        splits=splits,
                        protocols=[proto_name],
                        lineages=["Myeloid", "B_Plasma"],
                        representations=["PCA-32"],
                        models=["MeanPool-Linear"],
                        scgpt_enc=None,
                        mmap_cache=None,
                        n_steps=10,
                        device_pref="cpu",
                        all_input_paths=prod_inputs,
                        fit_only=False,
                        on_phase_a_complete=_record_phase_a,
                    )
                # ALL 2 lineages' Phase A fits finished with ZERO target cohort files touched before Phase B failed!
                assert len(phase_a_events) == 1
                assert phase_a_events[0][0] == proto_name
                assert phase_a_events[0][1] == 2
                assert not any(target_cohort in p for p in phase_a_events[0][2])
            else:
                prod_out = tier1_mod._execute_tier1_protocols(
                    mirror_root,
                    splits=splits,
                    protocols=[proto_name],
                    lineages=["Myeloid", "B_Plasma"],
                    representations=["PCA-32"],
                    models=["MeanPool-Linear"],
                    scgpt_enc=None,
                    mmap_cache=None,
                    n_steps=10,
                    device_pref="cpu",
                    all_input_paths=prod_inputs,
                    fit_only=True,
                )
                assert len(prod_out["fit_only_records"]) == 2
                assert not any(target_cohort in p for p in prod_out["accessed_input_paths"])

            # P0 #1 (Round 2): Real configs/stage_test_dag.yaml reader + numeric Tier-0 release gate checks!
            if proto_name == "LOCO_245_to_164":
                tier0_spec = importlib.util.spec_from_file_location(
                    "m4_tier0_pilot_test03", repo_root / "scripts" / "m4_tier0_resource_pilot.py"
                )
                assert tier0_spec is not None and tier0_spec.loader is not None
                tier0_mod = importlib.util.module_from_spec(tier0_spec)
                tier0_spec.loader.exec_module(tier0_mod)

                # Both readers MUST parse real configs/stage_test_dag.yaml without KeyError!
                j_rep0 = tier0_mod.verify_stage_junit_report(repo_root, stage="M4_TIER0_TIER1")
                j_rep1 = tier1_mod._verify_junit_stage_tests(repo_root, stage="M4_TIER0_TIER1")
                assert j_rep0["required_test_ids"] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 16]
                assert "missing_canonical_tests" in j_rep1

                # Mirror fixture with green booleans but failing numeric perm_diff=0.01 MUST be rejected!
                bad_pilot_dir = mirror_root / "artifacts" / "m4"
                bad_pilot_dir.mkdir(parents=True, exist_ok=True)
                (mirror_root / "configs").mkdir(parents=True, exist_ok=True)
                os.symlink(
                    repo_root / "configs" / "stage_test_dag.yaml",
                    mirror_root / "configs" / "stage_test_dag.yaml",
                )
                green_checks = {
                    "sandbox_active_bwrap_or_fallback": True,
                    "scgpt_strict_load_and_parity_pass": True,
                    "scgpt_mmap_cross_backend_parity_pass": True,
                    "real_cell_eval_perm_invariant": True,
                    "scgpt_sample_min_2000_cells": True,
                    "mil_train_min_200_steps": True,
                    "stage_tests_1_to_9_and_16_passed": True,
                    "mmap_warm_cache_100pct_hit": True,
                    "all_pca32_core3_evaluable": True,
                    "all_scgpt512_core3_evaluable": True,
                    "peak_cpu_rss_under_16gib": True,
                }
                (bad_pilot_dir / "tier0_resource_pilot.json").write_text(
                    json.dumps(
                        {
                            "tier0_gate_passed": True,
                            "gate_checks": green_checks,
                            "n_steps": 200,
                            "scgpt_2000_cell_benchmark": {"n_cells": 2000, "real_64cell_perm_max_abs_diff": 0.01},
                            "mmap_cross_backend_parity_max_abs_diff": 1e-7,
                        }
                    ),
                    encoding="utf-8",
                )
                with pytest.raises(RuntimeError, match="real_64cell_perm_max_abs_diff"):
                    tier1_mod._validate_tier0_release_gate(mirror_root)

                # And failing numeric mmap parity (1e-4 >= 1e-5) behind green boolean MUST be rejected!
                (bad_pilot_dir / "tier0_resource_pilot.json").write_text(
                    json.dumps(
                        {
                            "tier0_gate_passed": True,
                            "gate_checks": green_checks,
                            "n_steps": 200,
                            "scgpt_2000_cell_benchmark": {"n_cells": 2000, "real_64cell_perm_max_abs_diff": 0.0},
                            "mmap_cross_backend_parity_max_abs_diff": 1e-4,
                        }
                    ),
                    encoding="utf-8",
                )
                with pytest.raises(RuntimeError, match="mmap_cross_backend_parity_max_abs_diff"):
                    tier1_mod._validate_tier0_release_gate(mirror_root)
        finally:
            _restore_mirror_perms(mirror_root)

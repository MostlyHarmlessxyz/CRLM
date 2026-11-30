"""Test 16 (M0/M8): Provenance DAG tamper detection, firewall-before-hash registration, atomic retry, schema validation, and orphan blocking."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from crlm_v2.infra.firewall import (
    FirewallViolationError,
    M5_REQUIRED_FROZEN_ARTIFACTS,
    M5_REQUIRED_TEST_IDS,
)
from crlm_v2.infra.provenance import (
    ProvenanceDAG,
    sha256_file,
    validate_m0_extaudit_artifacts,
    verify_v2_integrity,
)


def _create_m5_lock(root: Path) -> None:
    m5_dir = root / "artifacts" / "m5"
    m5_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "artifacts/m5/m5_stage_verification.json": {
            "stage": "M5_FREEZE",
            "passed": True,
            "required_test_ids": list(M5_REQUIRED_TEST_IDS),
            "total_tests": len(M5_REQUIRED_TEST_IDS),
            "passed_tests": len(M5_REQUIRED_TEST_IDS),
            "failed_tests": 0,
            "error_tests": 0,
            "skipped_tests": 0,
            "pytest_returncode": 0,
            "missing_canonical_tests": [],
            "missing_files": [],
            "placeholder_findings": [],
            "zero_collected_files": [],
        },
        "artifacts/m5/nominated_candidates.json": {"candidates": []},
        "artifacts/m5/frozen_lr_family.json": {"axes": []},
        "artifacts/m5/deployed_models_manifest.json": {"models": ["PairedBgMIL"]},
        "artifacts/m5/power_simulation_2d.json": {"n_simulations": 10000},
    }
    digests = {}
    for rel, obj in payloads.items():
        p = root / rel
        p.write_text(json.dumps(obj), encoding="utf-8")
        digests[rel] = sha256_file(p)
    assert tuple(payloads.keys()) == M5_REQUIRED_FROZEN_ARTIFACTS
    (m5_dir / "FREEZE_LOCK.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "stage": "M5_FREEZE",
                "stage_verification_passed": True,
                "required_test_ids": list(M5_REQUIRED_TEST_IDS),
                "frozen_artifact_sha256": digests,
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.stage_m0
def test_provenance_detects_tampering_and_orphan_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Canonical Test 16: 1-byte tamper, orphan CSV, firewall-before-hash in record_artifact, atomic retry, and empty-gate rejection."""
    cfg_dir = tmp_path / "configs"
    art_dir = tmp_path / "artifacts" / "m1"
    cache_dir = tmp_path / "artifacts" / "v2_cache"
    vault_dir = tmp_path / "data" / "raw" / "vault_external" / "GSE178318"
    cfg_dir.mkdir(parents=True)
    art_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    vault_dir.mkdir(parents=True)

    cfg_file = cfg_dir / "frozen_cfg.yaml"
    cfg_file.write_text("threshold: 0.50\n", encoding="utf-8")

    csv_file = art_dir / "survival_table.csv"
    csv_file.write_text("cohort,n_pairs\nGSE245552,13\nGSE164522,10\n", encoding="utf-8")

    (cache_dir / "scratch.json").write_text('{"ok": true}\n', encoding="utf-8")

    dag = ProvenanceDAG(tmp_path)
    dag.record_artifact(cfg_file, stage="M0", producer="test_setup")
    dag.record_artifact(csv_file, stage="M1_M2", producer="test_setup", inputs=[cfg_file])
    dag.save()

    # 1. Clean baseline MUST pass
    clean_rep = verify_v2_integrity(tmp_path)
    assert clean_rep.ok is True, f"Clean DAG failed unexpectedly: {clean_rep.to_dict()}"
    assert clean_rep.verified_nodes == 2
    assert clean_rep.verified_inputs == 1

    # 2. Tamper 1 single byte in tracked CSV (exact same length) -> MUST fail with SHA256_MISMATCH
    orig_bytes = csv_file.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-2] = ord("9") if tampered[-2] != ord("9") else ord("8")
    assert len(tampered) == len(orig_bytes)
    csv_file.write_bytes(bytes(tampered))

    tamper_rep = verify_v2_integrity(tmp_path)
    assert tamper_rep.ok is False
    assert any(i.code == "SHA256_MISMATCH" and i.path == "artifacts/m1/survival_table.csv" for i in tamper_rep.issues)

    csv_file.write_bytes(orig_bytes)
    assert verify_v2_integrity(tmp_path).ok is True

    # 3. Drop an untracked orphan CSV into artifacts/ -> MUST fail with ORPHAN_ARTIFACT
    orphan_csv = art_dir / "rogue_untracked_table.csv"
    orphan_csv.write_text("fake,value\n1,999\n", encoding="utf-8")

    orphan_rep = verify_v2_integrity(tmp_path)
    assert orphan_rep.ok is False
    assert any(
        i.code == "ORPHAN_ARTIFACT" and i.path == "artifacts/m1/rogue_untracked_table.csv"
        for i in orphan_rep.issues
    )
    orphan_csv.unlink()
    assert verify_v2_integrity(tmp_path).ok is True

    compressed = [art_dir / f"unregistered.{suffix}.gz" for suffix in ("csv", "tsv", "parquet")]
    for path in compressed:
        path.write_bytes(b"synthetic compressed artifact")
    orphan_paths = {i.path for i in verify_v2_integrity(tmp_path).issues if i.code == "ORPHAN_ARTIFACT"}
    assert orphan_paths == {path.relative_to(tmp_path).as_posix() for path in compressed}
    for path in compressed:
        path.unlink()

    dag_path = tmp_path / "artifacts" / "provenance_dag.json"
    original_dag = dag_path.read_bytes()
    escaped = json.loads(original_dag)
    escaped["nodes"][csv_file.relative_to(tmp_path).as_posix()]["inputs"][0]["path"] = "../outside.csv"
    dag_path.write_text(json.dumps(escaped), encoding="utf-8")
    escaped_report = verify_v2_integrity(tmp_path)
    assert any(issue.code == "INPUT_OUTSIDE_REPO" and issue.path == "../outside.csv" for issue in escaped_report.issues)
    dag_path.write_bytes(original_dag)

    # 4. Tamper 1 byte in upstream input config -> MUST fail with SHA256_MISMATCH and INPUT_SHA256_MISMATCH
    orig_cfg = cfg_file.read_bytes()
    cfg_file.write_bytes(orig_cfg.replace(b"0.50", b"0.51"))
    input_rep = verify_v2_integrity(tmp_path)
    assert input_rep.ok is False
    codes = {i.code for i in input_rep.issues}
    assert "SHA256_MISMATCH" in codes
    assert "INPUT_SHA256_MISMATCH" in codes

    # 4b. Drift protection: allow_overwrite_digest=False refuses silently overwriting changed frozen config
    dag_drift = ProvenanceDAG(tmp_path)
    with pytest.raises(RuntimeError, match="SHA-256 drift"):
        dag_drift.record_artifact(cfg_file, stage="M0", producer="test_setup", allow_overwrite_digest=False)

    cfg_file.write_bytes(orig_cfg)

    # 5. Concurrent producer merge-save AND atomic retry after simulated os.replace storage failure
    dag_a = ProvenanceDAG(tmp_path)
    dag_b = ProvenanceDAG(tmp_path)
    extra_a = art_dir / "worker_a.csv"
    extra_b = art_dir / "worker_b.csv"
    extra_a.write_text("k,v\na,1\n", encoding="utf-8")
    extra_b.write_text("k,v\nb,2\n", encoding="utf-8")
    dag_a.record_artifact(extra_a, stage="M1_M2", producer="worker_a")
    dag_a.save()

    # Update extra_a and simulate transient os.replace failure on dag_a; retry MUST NOT drop the update!
    extra_a.write_text("k,v\na,99\n", encoding="utf-8")
    dag_a.record_artifact(extra_a, stage="M1_M2", producer="worker_a")
    real_replace = os.replace

    def _boom_replace(src, dst):
        raise OSError("simulated storage failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated storage failure"):
        dag_a.save()
    monkeypatch.setattr(os, "replace", real_replace)
    dag_a.save()  # retry MUST still persist the updated sha256!

    dag_b.record_artifact(extra_b, stage="M1_M2", producer="worker_b")
    dag_b.save()
    reloaded = ProvenanceDAG(tmp_path)
    assert reloaded.nodes["artifacts/m1/worker_a.csv"]["sha256"] == sha256_file(extra_a)
    assert "artifacts/m1/worker_b.csv" in reloaded.nodes
    assert verify_v2_integrity(tmp_path).ok is True

    # 6a. record_artifact MUST enforce stage firewall BEFORE reading/hashing ANY sealed external bytes!
    ext_file = vault_dir / "sealed_counts.mtx.gz"
    ext_file.write_bytes(b"sealed_external_bytes")
    bad_m0_node = tmp_path / "artifacts" / "m0" / "bad_leak_node.json"
    bad_m0_node.parent.mkdir(parents=True, exist_ok=True)
    bad_m0_node.write_text('{"bad": true}\n', encoding="utf-8")
    if os.geteuid() != 0:
        os.chmod(ext_file, 0o000)
    try:
        dag_bad = ProvenanceDAG(tmp_path)
        with pytest.raises(FirewallViolationError):
            dag_bad.record_artifact(bad_m0_node, stage="M0", producer="bad", inputs=[ext_file])
        assert "artifacts/m0/bad_leak_node.json" not in dag_bad.nodes
    finally:
        if os.geteuid() != 0:
            os.chmod(ext_file, stat.S_IRUSR | stat.S_IWUSR)

    # 6b. Legitimate M6 node (requires valid FREEZE_LOCK) is skipped by M0 stage-scoped verification without touching ext_file
    _create_m5_lock(tmp_path)
    m6_out = tmp_path / "artifacts" / "m6" / "eval.json"
    m6_out.parent.mkdir(parents=True, exist_ok=True)
    m6_out.write_text('{"score": 0.8}\n', encoding="utf-8")
    dag_m6 = ProvenanceDAG(tmp_path)
    dag_m6.record_artifact(m6_out, stage="M6", producer="m6_eval", inputs=[ext_file])
    dag_m6.save()

    ext_file.write_bytes(b"corrupted_later_stage_external")
    m0_scoped = verify_v2_integrity(
        tmp_path,
        scan_dirs=[cfg_dir],
        allowed_stages={"M0"},
        firewall_stage="M0",
    )
    assert m0_scoped.ok is True
    assert m0_scoped.verified_nodes == 1
    assert m0_scoped.skipped_out_of_scope_nodes >= 4

    # 6c. Manually injected forbidden vault_external input on an M0 DAG JSON node is caught by verify_v2_integrity
    dag_json_path = tmp_path / "artifacts" / "provenance_dag.json"
    raw_dag = json.loads(dag_json_path.read_text(encoding="utf-8"))
    raw_dag["nodes"]["artifacts/m0/bad_leak_node.json"] = {
        "path": "artifacts/m0/bad_leak_node.json",
        "sha256": sha256_file(bad_m0_node),
        "size_bytes": bad_m0_node.stat().st_size,
        "stage": "M0",
        "producer": "injected",
        "inputs": [{"path": "data/raw/vault_external/GSE178318/sealed_counts.mtx.gz", "sha256": "0" * 64}],
    }
    dag_json_path.write_text(json.dumps(raw_dag, indent=2), encoding="utf-8")
    injected_rep = verify_v2_integrity(
        tmp_path,
        scan_dirs=[cfg_dir],
        allowed_stages={"M0"},
        firewall_stage="M0",
    )
    assert injected_rep.ok is False
    assert any(i.code == "FIREWALL_VIOLATION" for i in injected_rep.issues)

    # 7. Empty `{}` OR arithmetically contradictory feasibility gate JSON MUST fail validate_m0_extaudit_artifacts()
    (tmp_path / "artifacts" / "m0" / "external_feasibility_gate.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "artifacts" / "m0" / "external_feasibility_report.md").write_text("# empty\n", encoding="utf-8")
    (tmp_path / "artifacts" / "m0" / "pascient_availability.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty JSON object"):
        validate_m0_extaudit_artifacts(tmp_path)

    # 7a. Contradictory DUAL_SOURCE_FEASIBLE with 0 combined pairs AND missing gse225857_raw_per_library_features MUST fail!
    contradictory_gate = {
        "schema_version": "2.7.0",
        "gate_decision": {
            "recommended_route": "DUAL_SOURCE_FEASIBLE",
            "level1_structurally_reachable": False,
            "rationale": "contradictory test",
            "verified_ceilings": {
                "gse315534_n_pair_max": 0,
                "gse315534_n_quartet_max": 0,
                "gse225857_n_pair_max": 0,
                "gse225857_n_quartet_max": 0,
                "ext_e1_combined_n_pair_max": 0,
                "ext_e1_combined_n_quartet_max": 0,
                "ext_e1_min_one_sided_signflip_p": 1.0,
                "ext_e1_min_holm_p_m3": 1.0,
            },
        },
        "gse225857_identity_audit": {
            "code_classifications": {"s0107": {"classification": "UNTRACEABLE_CODE_ONLY"}},
            "summary": {"traceable": 0},
        },
        "binomial_quartet_survival_table": [{"eta": 0.1, "p_ge_3": 0.0}],
    }
    (tmp_path / "artifacts" / "m0" / "external_feasibility_gate.json").write_text(
        json.dumps(contradictory_gate), encoding="utf-8"
    )
    (tmp_path / "artifacts" / "m0" / "pascient_availability.json").write_text(
        json.dumps(
            {
                "status": "UNAVAILABLE_AUTHOR_GATED",
                "author_contact_performed": False,
                "public_weights_downloadable_without_author_contact": False,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "artifacts" / "m0" / "external_feasibility_report.md").write_text(
        "DUAL_SOURCE_FEASIBLE " + ("x" * 220), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="contradictory"):
        validate_m0_extaudit_artifacts(tmp_path)

    # Fix route to downgrade, still omit gse225857_raw_per_library_features -> MUST fail!
    contradictory_gate["gate_decision"]["recommended_route"] = (
        "EXTERNAL_DUAL_SOURCE_LEVEL1_UNREACHABLE_DOWNGRADE_TO_LEVEL2"
    )
    (tmp_path / "artifacts" / "m0" / "external_feasibility_gate.json").write_text(
        json.dumps(contradictory_gate), encoding="utf-8"
    )
    (tmp_path / "artifacts" / "m0" / "external_feasibility_report.md").write_text(
        "EXTERNAL_DUAL_SOURCE_LEVEL1_UNREACHABLE_DOWNGRADE_TO_LEVEL2 " + ("x" * 220), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="gse225857_raw_per_library_features"):
        validate_m0_extaudit_artifacts(tmp_path)

    # 7b. Verify bootstrap_m0 fails on config drift BEFORE rewriting hardware_parity_report.json
    import importlib.util

    bs_spec = importlib.util.spec_from_file_location(
        "m0_bootstrap_infra_testmod",
        Path(__file__).resolve().parents[1] / "scripts" / "m0_bootstrap_infra.py",
    )
    assert bs_spec is not None and bs_spec.loader is not None
    bs_mod = importlib.util.module_from_spec(bs_spec)
    bs_spec.loader.exec_module(bs_mod)

    iso_bs = tmp_path / "iso_bootstrap"
    (iso_bs / "data" / "raw" / "dev" / "GSE245552").mkdir(parents=True)
    (iso_bs / "data" / "raw" / "dev" / "GSE164522").mkdir(parents=True)
    (iso_bs / "configs").mkdir(parents=True)
    (iso_bs / "artifacts" / "m0").mkdir(parents=True)
    for rel in bs_mod.REQUIRED_STATIC_CONFIGS:
        (iso_bs / rel).write_text("v1\n", encoding="utf-8")
    sentinel_parity = iso_bs / "artifacts" / "m0" / "hardware_parity_report.json"
    sentinel_parity.write_text('{"sentinel": "must_not_be_overwritten_on_drift"}\n', encoding="utf-8")
    bs_dag = ProvenanceDAG(iso_bs)
    for rel in bs_mod.REQUIRED_STATIC_CONFIGS:
        bs_dag.record_artifact(iso_bs / rel, stage="M0", producer="test")
    bs_dag.save()
    # Introduce unauthorized config drift on datasets_v2.yaml
    (iso_bs / "configs" / "datasets_v2.yaml").write_text("v2_drifted\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 drift"):
        bs_mod.bootstrap_m0(iso_bs, run_tests=False, relock=False, require_extaudit=False)
    assert json.loads(sentinel_parity.read_text(encoding="utf-8")) == {
        "sentinel": "must_not_be_overwritten_on_drift"
    }

    # 8. Delete tracked artifact -> MUST fail with MISSING_ARTIFACT
    csv_file.unlink()
    missing_rep = verify_v2_integrity(tmp_path, allowed_stages={"M1_M2"})
    assert missing_rep.ok is False
    assert any(i.code == "MISSING_ARTIFACT" and i.path == "artifacts/m1/survival_table.csv" for i in missing_rep.issues)


@pytest.mark.stage_m0
def test_repo_m0_provenance_nodes_match_disk(repo_root: Path) -> None:
    """Verify ALL M0 configs and artifacts/m0/ pass schema validation, report->gate DAG edge, and 0-orphan integrity."""
    dag_file = repo_root / "artifacts" / "provenance_dag.json"
    if not dag_file.is_file():
        pytest.fail("artifacts/provenance_dag.json missing — run scripts/m0_bootstrap_infra.py first.")

    # 1. Validate semantic schema & decision fields of M0 external feasibility + PaSCient deliverables
    ext_summary = validate_m0_extaudit_artifacts(repo_root)
    assert ext_summary["recommended_route"] in {
        "DUAL_SOURCE_FEASIBLE",
        "EXTERNAL_DUAL_SOURCE_LEVEL1_UNREACHABLE_DOWNGRADE_TO_LEVEL2",
    }

    # 2. Validate DAG registration, SHA-256 digests, and report -> gate input lineage edge
    dag = ProvenanceDAG(repo_root, dag_path=dag_file)
    m0_nodes = {k: v for k, v in dag.nodes.items() if v.get("stage") == "M0"}
    assert len(m0_nodes) >= 18, f"Expected >=18 registered M0 nodes in provenance_dag.json, got {len(m0_nodes)}"

    mandatory_m0 = [
        "artifacts/m0/hardware_parity_report.json",
        "artifacts/m0/m0_infra_manifest.json",
        "artifacts/m0/external_feasibility_gate.json",
        "artifacts/m0/external_feasibility_report.md",
        "artifacts/m0/pascient_availability.json",
    ]
    for rel in mandatory_m0:
        assert rel in m0_nodes, f"Mandatory M0 deliverable not registered in provenance_dag.json: {rel}"
        assert (repo_root / rel).is_file(), f"Mandatory M0 deliverable missing on disk: {rel}"
        assert sha256_file(repo_root / rel) == m0_nodes[rel]["sha256"]

    report_inputs = {inp["path"] for inp in m0_nodes["artifacts/m0/external_feasibility_report.md"].get("inputs", [])}
    assert "artifacts/m0/external_feasibility_gate.json" in report_inputs, (
        "external_feasibility_report.md MUST record external_feasibility_gate.json as a DAG input edge."
    )

    # 3. Stage-scoped verification across BOTH configs/ and artifacts/m0/: ZERO orphans, ZERO vault reads!
    rep = verify_v2_integrity(
        repo_root,
        dag_path=dag_file,
        scan_dirs=[repo_root / "configs", repo_root / "artifacts" / "m0"],
        allowed_stages={"M0"},
        firewall_stage="M0",
    )
    assert rep.ok is True, f"Live repo M0 provenance check failed: {json.dumps(rep.to_dict(), indent=2)}"

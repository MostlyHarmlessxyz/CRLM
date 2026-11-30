"""Test 1 (M0): OS-level mount/permission isolation, static exposure ledger, RNG seed32/64 & AST guards, DAG verifier."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.decomposition import NMF

from crlm_v2.infra.backend_probe import run_backend_probe
from crlm_v2.infra.cli import main as cli_main
from crlm_v2.infra.determinism import (
    SEED32_MAX,
    SEED64_MAX,
    derive_seed32,
    derive_seed64,
    make_numpy_rng,
    scan_file_for_determinism_violations,
    scan_source_tree_for_determinism_violations,
)
from crlm_v2.infra.firewall import (
    FirewallViolationError,
    M5_REQUIRED_FROZEN_ARTIFACTS,
    M5_REQUIRED_TEST_IDS,
    guarded_open,
    guarded_subprocess_run,
    scan_codebase_for_leakage_violations,
    scan_file_for_leakage_violations,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.provenance import sha256_file
from crlm_v2.infra.sandbox_runner import (
    SandboxIsolationError,
    assert_stage_sandbox_active,
    build_bwrap_command,
    is_bwrap_functional,
    run_sandboxed,
    verify_vault_permission_fallback,
)
from crlm_v2.infra.stage_verifier import (
    detect_placeholder_tests,
    load_stage_dag,
    verify_stage,
)


def _make_valid_freeze_lock(root: Path) -> Path:
    """Create a complete schema-valid M5 FREEZE_LOCK.json with all 5 mandatory Part 05 deliverables and digests."""
    m5_dir = root / "artifacts" / "m5"
    m5_dir.mkdir(parents=True, exist_ok=True)

    artifact_payloads = {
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
        "artifacts/m5/nominated_candidates.json": {"schema_version": "2.7.0", "candidates": []},
        "artifacts/m5/frozen_lr_family.json": {"schema_version": "2.7.0", "axes": []},
        "artifacts/m5/deployed_models_manifest.json": {"schema_version": "2.7.0", "models": ["PairedBgMIL"]},
        "artifacts/m5/power_simulation_2d.json": {"schema_version": "2.7.0", "n_simulations": 10000},
    }
    frozen_digests = {}
    for rel, obj in artifact_payloads.items():
        p = root / rel
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        frozen_digests[rel] = sha256_file(p)

    assert tuple(artifact_payloads.keys()) == M5_REQUIRED_FROZEN_ARTIFACTS

    lock_payload = {
        "schema_version": "2.7.0",
        "stage": "M5_FREEZE",
        "stage_verification_passed": True,
        "required_test_ids": list(M5_REQUIRED_TEST_IDS),
        "frozen_artifact_sha256": frozen_digests,
    }
    lock_path = m5_dir / "FREEZE_LOCK.json"
    lock_path.write_text(json.dumps(lock_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock_path


@pytest.mark.stage_m0
def test_os_mount_isolation_and_static_ledger(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical Test 1: verify OS-level isolation (bwrap + assert_stage_sandbox_active) and static ledger."""
    # Outside sandbox, startup guard MUST reject direct execution
    with pytest.raises(SandboxIsolationError):
        assert_stage_sandbox_active("M1_M2", repo_root=repo_root)

    bwrap_ok, _detail = is_bwrap_functional()
    if bwrap_ok:
        isolated = tmp_path / "sandbox_repo"
        (isolated / "configs").mkdir(parents=True)
        (isolated / "src").symlink_to(repo_root / "src", target_is_directory=True)
        (isolated / ".venv-v2").symlink_to(repo_root / ".venv-v2", target_is_directory=True)
        for cohort in ("GSE245552", "GSE164522"):
            (isolated / "data" / "raw" / "dev" / cohort).mkdir(parents=True)
        (isolated / "data" / "raw" / "vault_external").mkdir()
        protected_dirs = ("m6", "m6_unsealed_staging", "m7", "m8")
        for name in protected_dirs:
            probe = isolated / "artifacts" / name / "held_out.csv"
            probe.parent.mkdir(parents=True)
            probe.write_text("synthetic\n", encoding="utf-8")
            with pytest.raises(FirewallViolationError, match="Post-freeze artifacts"):
                guarded_open(probe, stage="M5_FREEZE", repo_root=isolated)
        monkeypatch.setenv("PYTHONPATH", str(isolated / "src"))
        probe_code = """
import json, os
from pathlib import Path
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active

sb_info = assert_stage_sandbox_active("M1_M2")
repo = Path(os.environ["CRLM_REPO_ROOT"])
vault = repo / "data" / "raw" / "vault_external"
dev = repo / "data" / "raw" / "dev"
git_main = repo / ".git" / "refs" / "heads" / "main"
git_dir = repo / ".git"
legacy_cache = Path("/home") / os.environ.get("USER", "mostly_harmless") / ".cache" / "crlm"

dev_ro_blocked = False
try:
    with open(dev / "_sandbox_write_probe.tmp", "w") as fh:
        fh.write("x")
except OSError:
    dev_ro_blocked = True

cfg_ro_blocked = False
try:
    with open(repo / "configs" / "_sandbox_write_probe.tmp", "w") as fh:
        fh.write("x")
except OSError:
    cfg_ro_blocked = True

art_probe = repo / "artifacts" / "v2_cache" / "_sandbox_rw_probe.tmp"
art_probe.write_text("ok", encoding="utf-8")
art_rw_ok = art_probe.read_text(encoding="utf-8") == "ok"
art_probe.unlink()

postfreeze_inaccessible = all(
    not os.access(repo / 'artifacts' / name, os.R_OK)
    and not os.access(repo / 'artifacts' / name, os.X_OK)
    and not os.access(repo / 'artifacts' / name / 'held_out.csv', os.F_OK)
    for name in ('m6', 'm6_unsealed_staging', 'm7', 'm8')
)

vault_open_blocked = False
try:
    os.listdir(vault)
except OSError:
    vault_open_blocked = True

print(json.dumps({
    "sb_info": sb_info,
    "sandbox_active": os.environ.get("CRLM_SANDBOX_ACTIVE"),
    "vault_exists": vault.exists(),
    "vault_open_blocked": vault_open_blocked,
    "dev_exists": dev.exists(),
    "dev_has_245": (dev / "GSE245552").is_dir(),
    "dev_has_164": (dev / "GSE164522").is_dir(),
    "git_dir_exists": git_dir.exists(),
    "git_main_exists": git_main.exists(),
    "legacy_cache_exists": legacy_cache.exists(),
    "dev_ro_blocked": dev_ro_blocked,
    "cfg_ro_blocked": cfg_ro_blocked,
    "art_rw_ok": art_rw_ok,
    "postfreeze_inaccessible": postfreeze_inaccessible,
    "home_env": os.environ.get("HOME", ""),
    "xdg_cache": os.environ.get("XDG_CACHE_HOME", ""),
    "torch_home": os.environ.get("TORCH_HOME", ""),
    "hf_home": os.environ.get("HF_HOME", ""),
    "numba_cache": os.environ.get("NUMBA_CACHE_DIR", ""),
}))
"""
        proc = run_sandboxed(
            [str(isolated / ".venv-v2" / "bin" / "python"), "-c", probe_code],
            stage="M1_M2",
            repo_root=isolated,
            allow_gpu=False,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"Sandboxed probe failed (rc={proc.returncode}): {proc.stderr}"
        payload = json.loads(proc.stdout.strip())

        assert payload["sb_info"]["mode"] == "bwrap"
        assert payload["sandbox_active"] == "1"
        assert payload["vault_exists"] is False, "vault_external/ MUST NOT exist inside M1-M5 sandbox!"
        assert payload["vault_open_blocked"] is True
        assert payload["git_dir_exists"] is False, ".git/ MUST NOT exist inside M1-M5 sandbox!"
        assert payload["git_main_exists"] is False
        assert payload["legacy_cache_exists"] is False, "~/.cache/crlm MUST NOT exist inside sandbox!"
        assert payload["dev_exists"] is True
        assert payload["dev_has_245"] is True
        assert payload["dev_has_164"] is True
        assert payload["dev_ro_blocked"] is True
        assert payload["cfg_ro_blocked"] is True
        assert payload["art_rw_ok"] is True
        assert payload["postfreeze_inaccessible"] is True

        expected_cache_prefix = str(isolated / "artifacts" / "v2_cache")
        for k in ("home_env", "xdg_cache", "torch_home", "hf_home", "numba_cache"):
            assert payload[k].startswith(expected_cache_prefix), f"{k} not redirected under v2_cache: {payload[k]}"
    else:
        vault = tmp_path / "data" / "raw" / "vault_external"
        vault.mkdir(parents=True)
        with pytest.raises(SandboxIsolationError):
            run_sandboxed(
                [sys.executable, "-c", "print('nope')"],
                stage="M1_M2",
                repo_root=tmp_path,
                force_permission_fallback=True,
            )


@pytest.mark.stage_m0
def test_permission_fallback_refuses_optout_0111_and_m6_spatial_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback requires explicit opt-in, rejects 0o111 vault dirs, blocks host ~/.cache/crlm*, enforces M6 GSE335552 0000, and redirects HOME."""
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    vault = tmp_path / "data" / "raw" / "vault_external"
    ext_178 = vault / "GSE178318"
    ext_335 = vault / "GSE335552"
    ext_178.mkdir(parents=True)
    ext_335.mkdir(parents=True)
    (ext_178 / "secret.txt").write_text("sealed\n", encoding="utf-8")
    (ext_335 / "xenium.h5").write_bytes(b"h5")

    # 1. Without explicit opt-in, unavailable bwrap refuses fallback automatically
    with pytest.raises(SandboxIsolationError, match="NOT explicitly opted in"):
        run_sandboxed(
            [sys.executable, "-c", "print('nope')"],
            stage="M1_M2",
            repo_root=tmp_path,
            bwrap_bin="/nonexistent/bwrap_missing",
        )

    # 2. Standard readable directory fails
    with pytest.raises(SandboxIsolationError):
        verify_vault_permission_fallback(vault)

    if os.geteuid() != 0:
        # 3. Execute/traverse-only (0o111) directory MUST ALSO fail
        os.chmod(vault, 0o111)
        try:
            with pytest.raises(SandboxIsolationError):
                verify_vault_permission_fallback(vault)
        finally:
            os.chmod(vault, stat.S_IRWXU)

        # 3b. Accessible host ~/.cache/crlm* MUST block non-bwrap permission fallback even with 0o000 vault!
        legacy_cache = fake_home / ".cache" / "crlm_legacy_probe"
        legacy_cache.mkdir(parents=True)
        os.chmod(vault, 0o000)
        try:
            with pytest.raises(SandboxIsolationError, match="legacy cache"):
                run_sandboxed(
                    [sys.executable, "-c", "print('should_block_legacy_cache')"],
                    stage="M1_M2",
                    repo_root=tmp_path,
                    force_permission_fallback=True,
                )
        finally:
            os.chmod(vault, stat.S_IRWXU)
            legacy_cache.rmdir()

        # 4. Mode 0o000 passes M1_M2 fallback (when no accessible ~/.cache/crlm*) AND redirects HOME into v2_cache/sandbox_home
        os.chmod(vault, 0o000)
        try:
            verify_vault_permission_fallback(vault)
            proc = run_sandboxed(
                [sys.executable, "-c", "import os; print(os.environ['HOME'])"],
                stage="M1_M2",
                repo_root=tmp_path,
                force_permission_fallback=True,
                capture_output=True,
                check=False,
            )
            assert proc.returncode == 0
            assert proc.stdout.strip().startswith(str(tmp_path / "artifacts" / "v2_cache" / "sandbox_home"))
        finally:
            os.chmod(vault, stat.S_IRWXU)

        # 5. M6 fallback with valid FREEZE_LOCK MUST block readable/traversable GSE335552 and allow 0o000 GSE335552
        _make_valid_freeze_lock(tmp_path)
        with pytest.raises(SandboxIsolationError):
            run_sandboxed(
                [sys.executable, "-c", "print('m6_should_fail')"],
                stage="M6",
                repo_root=tmp_path,
                force_permission_fallback=True,
            )
        os.chmod(ext_335, 0o111)
        try:
            with pytest.raises(SandboxIsolationError):
                run_sandboxed(
                    [sys.executable, "-c", "print('m6_0111_should_fail')"],
                    stage="M6",
                    repo_root=tmp_path,
                    force_permission_fallback=True,
                )
        finally:
            os.chmod(ext_335, stat.S_IRWXU)

        os.chmod(ext_335, 0o000)
        try:
            proc_m6 = run_sandboxed(
                [sys.executable, "-c", "print('m6_ok')"],
                stage="M6",
                repo_root=tmp_path,
                force_permission_fallback=True,
                capture_output=True,
                check=False,
            )
            assert proc_m6.returncode == 0
            assert proc_m6.stdout.strip() == "m6_ok"
        finally:
            os.chmod(ext_335, stat.S_IRWXU)


@pytest.mark.stage_m0
def test_firewall_guarded_open_freeze_lock_and_m6_spatial_isolation(repo_root: Path, tmp_path: Path) -> None:
    """Verify guarded_open, M0_METADATA_ONLY cohort/file allowlist, mandatory SHA-256 logging, strict FREEZE_LOCK, and M6 spatial gate."""
    audit_log = tmp_path / "firewall_audit.jsonl"

    iso = tmp_path / "iso_repo"
    (iso / "data" / "raw" / "dev" / "GSE245552").mkdir(parents=True)
    ext_225 = iso / "data" / "raw" / "vault_external" / "GSE225857"
    ext_178 = iso / "data" / "raw" / "vault_external" / "GSE178318"
    ext_335 = iso / "data" / "raw" / "vault_external" / "GSE335552"
    ext_225.mkdir(parents=True)
    ext_178.mkdir(parents=True)
    ext_335.mkdir(parents=True)

    (ext_225 / "clinical_table.tsv").write_text("patient_id\tsex\nP0107\tM\n", encoding="utf-8")
    (ext_225 / "GSM7058754_immune_meta.txt.gz").write_bytes(b"mixed_cell_meta_with_assay_cols")
    (ext_225 / "immune_counts.txt.gz").write_bytes(b"fake_counts")
    (ext_225 / "GSE225857_RAW.tar").write_bytes(b"fake_tar")
    (ext_225 / "supplement_clinical.pdf").write_bytes(b"%PDF-1.4 fake")
    (ext_178 / "matrix.mtx.gz").write_bytes(b"fake_mtx")
    (ext_178 / "clinical_table.tsv").write_text("patient_id\tsex\nP2\tF\n", encoding="utf-8")
    (ext_335 / "xenium_panel.h5").write_bytes(b"fake_h5")

    # 1. Block vault_external direct read, symlink, and .. traversal in M1_M2
    with pytest.raises(FirewallViolationError):
        guarded_open(ext_178 / "matrix.mtx.gz", "rb", stage="M1_M2", repo_root=iso, audit_log=audit_log)

    sneaky_link = tmp_path / "sneaky_dev_link"
    sneaky_link.symlink_to(iso / "data" / "raw" / "vault_external")
    with pytest.raises(FirewallViolationError):
        guarded_open(sneaky_link / "GSE178318" / "matrix.mtx.gz", "rb", stage="M1_M2", repo_root=iso, audit_log=audit_log)

    with pytest.raises(FirewallViolationError):
        guarded_open(
            iso / "data" / "raw" / "dev" / ".." / "vault_external" / "GSE178318" / "matrix.mtx.gz",
            "rb",
            stage="M1_M2",
            repo_root=iso,
            audit_log=audit_log,
        )

    # 2. M0_METADATA_ONLY: BLOCK M6-only cohort GSE178318 (even clinical table!), block mixed *meta.txt.gz,
    #    writes, counts, archives, PDFs on GSE225857; ALLOW pure clinical_table.tsv RO on GSE225857
    with pytest.raises(FirewallViolationError, match="NOT authorized for M0_METADATA_ONLY"):
        guarded_open(ext_178 / "clinical_table.tsv", "r", stage="M0_METADATA_ONLY", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        guarded_open(ext_225 / "clinical_table.tsv", "w", stage="M0_METADATA_ONLY", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        guarded_open(ext_225 / "GSM7058754_immune_meta.txt.gz", "rb", stage="M0_METADATA_ONLY", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        guarded_open(ext_225 / "immune_counts.txt.gz", "rb", stage="M0_METADATA_ONLY", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        guarded_open(ext_225 / "GSE225857_RAW.tar", "rb", stage="M0_METADATA_ONLY", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        guarded_open(ext_225 / "supplement_clinical.pdf", "rb", stage="M0_METADATA_ONLY", repo_root=iso, audit_log=audit_log)
    with guarded_open(
        ext_225 / "clinical_table.tsv",
        "r",
        stage="M0_METADATA_ONLY",
        repo_root=iso,
        audit_log=audit_log,
        compute_sha256=False,
    ) as fh:
        assert "patient_id" in fh.readline()

    # 3. Missing, dummy, or partial 1-file FREEZE_LOCK.json MUST be rejected by BOTH firewall & sandbox_runner
    with pytest.raises(FirewallViolationError):
        validate_path_access(ext_178 / "matrix.mtx.gz", stage="M6", mode="rb", repo_root=iso, audit_log=audit_log)
    with pytest.raises(SandboxIsolationError):
        run_sandboxed(["/bin/true"], stage="M6", repo_root=iso, allow_gpu=False, capture_output=True)

    (iso / "artifacts" / "m5").mkdir(parents=True, exist_ok=True)
    toy_model = iso / "artifacts" / "m5" / "toy_model.json"
    toy_model.write_text('{"toy": true}\n', encoding="utf-8")
    (iso / "artifacts" / "m5" / "FREEZE_LOCK.json").write_text(
        json.dumps(
            {
                "schema_version": "2.7.0",
                "stage": "M5_FREEZE",
                "stage_verification_passed": True,
                "required_test_ids": list(M5_REQUIRED_TEST_IDS),
                "frozen_artifact_sha256": {"artifacts/m5/toy_model.json": sha256_file(toy_model)},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FirewallViolationError, match="missing mandatory M5 deliverables"):
        validate_freeze_lock(iso)

    # 4. Complete valid FREEZE_LOCK.json unlocks GSE178318 in M6, STILL blocks GSE335552 in M6, unlocks GSE335552 in M7_M8
    _make_valid_freeze_lock(iso)
    assert validate_freeze_lock(iso)["stage"] == "M5_FREEZE"
    validate_path_access(ext_178 / "matrix.mtx.gz", stage="M6", mode="rb", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        validate_path_access(ext_335 / "xenium_panel.h5", stage="M6", mode="rb", repo_root=iso, audit_log=audit_log)
    validate_path_access(ext_335 / "xenium_panel.h5", stage="M7_M8", mode="rb", repo_root=iso, audit_log=audit_log)

    # Contradictory M5 stage verification reports (passed_tests=0, rc=1, missing canonical) MUST fail even with matching SHA-256!
    m5_ver = iso / "artifacts" / "m5" / "m5_stage_verification.json"
    orig_m5_ver = m5_ver.read_text(encoding="utf-8")
    lock_file = iso / "artifacts" / "m5" / "FREEZE_LOCK.json"
    orig_lock = lock_file.read_text(encoding="utf-8")
    for bad_patch in (
        {"skipped_tests": 1},
        {"passed_tests": 0},
        {"pytest_returncode": 1},
        {"missing_canonical_tests": ["Test 1:tests/test_01_os_isolation_and_ledger.py::test_os_mount_isolation_and_static_ledger"]},
    ):
        bad_ver = json.loads(orig_m5_ver)
        bad_ver.update(bad_patch)
        m5_ver.write_text(json.dumps(bad_ver), encoding="utf-8")
        rehashed_lock = json.loads(orig_lock)
        rehashed_lock["frozen_artifact_sha256"]["artifacts/m5/m5_stage_verification.json"] = sha256_file(m5_ver)
        lock_file.write_text(json.dumps(rehashed_lock), encoding="utf-8")
        with pytest.raises(FirewallViolationError):
            validate_freeze_lock(iso)
    m5_ver.write_text(orig_m5_ver, encoding="utf-8")
    lock_file.write_text(orig_lock, encoding="utf-8")

    bwrap_ok, _ = is_bwrap_functional()
    if bwrap_ok:
        m6_argv = build_bwrap_command(["/bin/true"], stage="M6", repo_root=iso, allow_gpu=False)
        m6_joined = " ".join(m6_argv)
        assert "GSE178318" in m6_joined
        assert "GSE335552" not in m6_joined

    # 5. Block ~/.cache/crlm* and .git in ALL stages
    with pytest.raises(FirewallViolationError):
        guarded_open("~/.cache/crlm_v1/embeddings.npy", "rb", stage="M6", repo_root=iso, audit_log=audit_log)
    with pytest.raises(FirewallViolationError):
        guarded_open(repo_root / ".git" / "refs" / "heads" / "main", "r", stage="M0", repo_root=repo_root, audit_log=audit_log)

    # 6. Block direct git, env git, and bash -c "git ..." subprocess wrappers
    for bad_cmd in (
        ["git", "show", "main:README.md"],
        ["env", "git", "show", "main:README.md"],
        ["bash", "-c", "git show main:README.md"],
        ["/bin/sh", "-c", "echo hi && /usr/bin/git log -n 1"],
    ):
        with pytest.raises(FirewallViolationError):
            guarded_subprocess_run(bad_cmd, stage="M0", repo_root=repo_root, audit_log=audit_log)

    # 7. Allowed DEV read ALWAYS logs real 64-hex cached SHA-256 even when compute_sha256=False is passed!
    ledger_path = repo_root / "configs" / "static_exposure_ledger.json"
    with guarded_open(
        ledger_path,
        "r",
        stage="M1_M2",
        repo_root=repo_root,
        audit_log=audit_log,
        compute_sha256=False,
    ) as fh:
        ledger = json.load(fh)
    assert ledger["policy"]["git_main_runtime_access_prohibited"] is True
    entries = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    allowed_ledger = [e for e in entries if e["allowed"] and e["resolved_path"] == str(ledger_path.resolve())]
    assert len(allowed_ledger) == 1
    assert isinstance(allowed_ledger[0]["sha256"], str) and len(allowed_ledger[0]["sha256"]) == 64


@pytest.mark.stage_m0
def test_static_configs_schema_enums_and_gate_axis(repo_root: Path) -> None:
    """Validate all 9 static M0 configs, canonical enums, Wang 2023 verified comparisons, GENCODE GRCh38 ref overlap, and DAG."""
    cfg = repo_root / "configs"

    ledger = json.loads((cfg / "static_exposure_ledger.json").read_text(encoding="utf-8"))
    expected_9 = {
        "GSE245552",
        "GSE164522",
        "GSE315534",
        "GSE225857",
        "E-MTAB-11536",
        "GSE178318",
        "GSE203608",
        "GSE298084",
        "GSE335552",
    }
    assert set(ledger["cohort_exposure_records"].keys()) == expected_9
    assert len(ledger["known_literature_directions"]) == 2
    for rec in ledger["known_literature_directions"]:
        assert "10.1126/sciadv.adf5464" in rec["citation"]
        assert "PMC10275599" in rec["citation"]
        assert rec["lm_vs_pt_established"] is False
        assert rec["verified_published_comparison"]
        assert rec["match_rule"]

    ds = yaml.safe_load((cfg / "datasets_v2.yaml").read_text(encoding="utf-8"))
    assert set(ds["cohorts"].keys()) == expected_9
    assert ds["cohorts"]["GSE245552"]["partition"] == "dev"
    assert ds["cohorts"]["GSE164522"]["partition"] == "dev"
    for ext_id in expected_9 - {"GSE245552", "GSE164522"}:
        assert ds["cohorts"][ext_id]["partition"] == "vault_external"

    subpop = yaml.safe_load((cfg / "frozen_subpop_gates.yaml").read_text(encoding="utf-8"))
    assert subpop["logic_system"] == "kleene_three_valued"
    assert subpop["unknown_never_satisfies_lt"] is True
    assert set(subpop["lineages"]["T_NK"]["subpopulations"].keys()) == {
        "All_T_NK",
        "CD8_T",
        "CD4_Conv",
        "Treg_FOXP3",
        "NK_CD3neg",
    }
    assert set(subpop["lineages"]["Myeloid"]["subpopulations"].keys()) == {
        "All_Myeloid",
        "Macrophage_Core",
        "Monocyte_Core",
        "cDC_Core",
    }
    assert set(subpop["lineages"]["B_Plasma"]["subpopulations"].keys()) == {
        "All_B_Plasma",
        "Plasma_MZB1",
        "B_Cell_MS4A1",
    }
    b_subs = subpop["lineages"]["B_Plasma"]["subpopulations"]
    assert b_subs["All_B_Plasma"]["priority_rank"] == 1
    assert b_subs["Plasma_MZB1"]["priority_rank"] == 2
    assert b_subs["B_Cell_MS4A1"]["priority_rank"] == 3

    lin = yaml.safe_load((cfg / "frozen_lineage_gate.yaml").read_text(encoding="utf-8"))
    assert lin["logic_system"] == "kleene_three_valued"
    assert lin["composite_branches"]["T_NK"]["op"] == "nanmax"
    assert set(lin["composite_branches"]["T_NK"]["inputs"]) == {"T", "NK"}

    g_gate = [line.strip() for line in (cfg / "gate_axis_g_gate.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    g_set = set(g_gate)
    assert len(g_gate) == len(g_set)
    assert 17000 <= len(g_gate) <= 20000
    assert not any(g.startswith("MT-") for g in g_gate)
    for ms in lin["marker_sets"].values():
        assert set(ms["markers"]).issubset(g_set)
    for lcfg in subpop["lineages"].values():
        assert set(lcfg["gate_exclusion_genes"]).issubset(g_set)

    hgnc = pd.read_parquet(cfg / "hgnc_canonical_v2026.parquet")
    assert len(hgnc) > 40000
    assert hgnc["approved_symbol"].is_unique
    assert hgnc.loc[hgnc["ensembl_gene_id"] != "", "ensembl_gene_id"].is_unique

    ont = json.loads((cfg / "allowed_ontologies.json").read_text(encoding="utf-8"))
    gencode_ref = ont["reference_axes"]["gate_axis_g_gate"]["construction_criteria"]["public_gencode_grch38_reference_verification"]
    assert gencode_ref["external_cohort_files_inspected"] is False
    assert gencode_ref["gencode_v32_grch38_10x_2020A"]["g_gate_overlap_fraction"] >= 0.99
    assert gencode_ref["gencode_v43_grch38_bd_rhapsody_wta"]["g_gate_overlap_fraction"] >= 0.99
    assert gencode_ref["gencode_v44_grch38_10x_2024A"]["g_gate_overlap_fraction"] >= 0.99
    assert gencode_ref["three_way_intersection_v32_v43_v44"]["g_gate_overlap_fraction"] >= 0.99
    assert ont["ontologies"]["omnipath_ligrecextra_human"]["required_direction_filter"] == (
        "is_directed == True and consensus_direction == True"
    )

    dag = load_stage_dag(repo_root=repo_root)
    assert dag["stages"]["M0"]["required_tests"] == [1, 16]
    assert dag["stages"]["M1_M2"]["required_tests"] == [1, 4, 5, 16]
    assert 10 not in dag["stages"]["M4_TIER0_TIER1"]["required_tests"]
    assert 12 not in dag["stages"]["M4_TIER0_TIER1"]["required_tests"]
    assert dag["stages"]["M5_FREEZE"]["required_tests"] == M5_REQUIRED_TEST_IDS
    assert dag["stages"]["M7_M8"]["required_tests"] == list(range(1, 17))
    for tid, tcfg in dag["tests"].items():
        assert isinstance(tcfg.get("canonical_name"), str) and tcfg["canonical_name"].strip(), (
            f"Test {tid} missing canonical_name in stage_test_dag.yaml"
        )


@pytest.mark.stage_m0
def test_derive_seed32_seed64_sklearn_ast_hygiene_and_probe_rng_isolation(
    repo_root: Path, tmp_path: Path
) -> None:
    """Verify seed32/64 bounds, AST scanners (incl. direct permutation import & native xgb.train), and probe RNG isolation."""
    seen32 = set()
    for i in range(200):
        s64 = derive_seed64("nmf_run", "Myeloid", 0, i)
        s32 = derive_seed32("nmf_run", "Myeloid", 0, i)
        assert 0 <= s64 <= SEED64_MAX
        assert 0 <= s32 <= SEED32_MAX
        assert s32 == (s64 & 0xFFFFFFFF)
        seen32.add(s32)
    assert len(seen32) == 200

    rng = make_numpy_rng("test_nmf_mat", 1)
    x_pos = np.abs(rng.standard_normal((24, 12))) + 0.1
    nmf_seed = derive_seed32("nmf_run", "Myeloid", 1, 7)
    w_a = NMF(n_components=3, init="random", random_state=nmf_seed, max_iter=500).fit_transform(x_pos)
    w_b = NMF(n_components=3, init="random", random_state=nmf_seed, max_iter=500).fit_transform(x_pos)
    assert np.array_equal(w_a, w_b)

    # Real codebase must have ZERO determinism or leakage AST violations
    code_roots = [repo_root / "src" / "crlm_v2", repo_root / "scripts"]
    assert scan_source_tree_for_determinism_violations(code_roots) == []
    assert scan_codebase_for_leakage_violations(code_roots) == []

    # Determinism AST scanner catches builtins.hash, direct `from numpy.random import permutation`,
    # transitive seed64, XGBClassifier(seed=...), AND native xgboost.train(params, ...)
    bad_det = tmp_path / "bad_det.py"
    bad_det.write_text(
        "import builtins\n"
        "import numpy as np\n"
        "from numpy.random import permutation\n"
        "import xgboost as xgb\n"
        "from sklearn.decomposition import NMF\n"
        "from xgboost import XGBClassifier\n"
        "x = builtins.hash('donor1')\n"
        "s1 = derive_seed64('x')\n"
        "s2 = s1\n"
        "m = NMF(n_components=2, random_state=s2)\n"
        "clf = XGBClassifier(seed=s2)\n"
        "params = {'objective': 'binary:logistic', 'seed': s2}\n"
        "bst = xgb.train(params, None)\n"
        "bst2 = xgb.train({'seed': derive_seed64('y')}, None)\n"
        "np.random.shuffle([1, 2, 3])\n"
        "p = permutation(10)\n",
        encoding="utf-8",
    )
    det_findings = scan_file_for_determinism_violations(bad_det)
    det_rules = [v.rule_id for v in det_findings]
    assert det_rules.count("BANNED_BUILTIN_HASH_SEED") >= 1
    assert det_rules.count("SEED64_PASSED_TO_SEED32_API") == 4
    assert det_rules.count("BANNED_GLOBAL_RNG") == 2

    # Leakage AST scanner catches multi-segment cache paths & env/sh git wrappers
    bad_leak = tmp_path / "bad_leak.py"
    bad_leak.write_text(
        "import os, subprocess\n"
        "from pathlib import Path\n"
        "p1 = Path.home() / '.cache' / 'crlm_v1'\n"
        "p2 = os.path.join('/tmp', '.cache', 'crlm')\n"
        "subprocess.run(['env', 'git', 'show', 'main:README.md'])\n"
        "subprocess.run(['bash', '-c', 'git log -n 1'])\n",
        encoding="utf-8",
    )
    leak_findings = scan_file_for_leakage_violations(bad_leak)
    leak_rules = [v.rule_id for v in leak_findings]
    assert leak_rules.count("PROHIBITED_LEGACY_CACHE_REF") == 2
    assert leak_rules.count("PROHIBITED_GIT_SUBPROCESS") == 2

    # Verify backend_probe does NOT mutate global Torch CPU RNG state & saved report passes contract
    torch.manual_seed(123456)
    state_before = torch.get_rng_state().clone()
    probe_out = tmp_path / "probe_check.json"
    rep = run_backend_probe(output_path=probe_out, batch_bags=4, cells_per_bag=16, in_dim=32)
    state_after = torch.get_rng_state()
    assert torch.equal(state_before, state_after), "run_backend_probe mutated global Torch RNG state!"
    assert rep["overall_pass"] is True
    assert rep["cpu"]["eval_dropout_disabled_exact"] is True

    hw_report_path = repo_root / "artifacts" / "m0" / "hardware_parity_report.json"
    assert hw_report_path.is_file()
    hw = json.loads(hw_report_path.read_text(encoding="utf-8"))
    assert hw["overall_pass"] is True
    assert hw["inference_contract"]["model_eval"] is True
    assert hw["inference_contract"]["requires_grad_false"] is True
    assert hw["inference_contract"]["torch_inference_mode"] is True
    assert hw["inference_contract"]["fp32_config"]["allow_tf32"] is False
    assert hw["cpu"]["repeat_max_abs_diff"] == 0.0
    if hw["xpu"]["available"]:
        assert hw["xpu"]["parity_pass"] is True
        assert hw["xpu"]["cpu_vs_xpu_max_abs_diff"] < 1e-5

    assert cli_main(["probe-backend", "--output", str(tmp_path / "cli_probe.json")]) == 0


@pytest.mark.stage_m0
def test_stage_verifier_rejects_placeholders_const_locals_missing_canon_and_stale_junit(tmp_path: Path) -> None:
    """Verify stage_verifier catches const-locals (`x = True; assert x`), omitted canonical_name, skips, and stale JUnit XML."""
    fake_test = tmp_path / "test_placeholder.py"
    fake_test.write_text(
        "import pytest\n"
        "def test_stub_true():\n"
        "    assert True\n"
        "def test_stub_arith():\n"
        "    assert 1 + 1 == 2\n"
        "def test_stub_const_local():\n"
        "    x = True\n"
        "    assert x\n"
        "def test_stub_pass():\n"
        "    pass\n"
        "@pytest.mark.skip(reason='lazy')\n"
        "def test_skipped():\n"
        "    val = len([1, 2])\n"
        "    assert val == 2\n",
        encoding="utf-8",
    )
    findings = detect_placeholder_tests(fake_test)
    flagged_names = {f.test_name for f in findings}
    assert {
        "test_stub_true",
        "test_stub_arith",
        "test_stub_const_local",
        "test_stub_pass",
        "test_skipped",
    }.issubset(flagged_names)

    (tmp_path / "configs").mkdir()
    (tmp_path / "tests").mkdir()
    companion_only = tmp_path / "tests" / "test_missing_canon.py"
    companion_only.write_text(
        "def test_companion_only():\n"
        "    data = [1, 2, 3]\n"
        "    assert sum(data) == 6\n",
        encoding="utf-8",
    )

    # 1. Omitting `canonical_name` from stage_test_dag.yaml MUST fail closed!
    no_canon_dag = {
        "schema_version": "2.7.0",
        "tests": {1: {"id": 1, "path": "tests/test_missing_canon.py", "owner_stage": "M0"}},
        "stages": {"M0": {"depends_on": [], "required_tests": [1]}},
    }
    dag_file = tmp_path / "configs" / "stage_test_dag.yaml"
    dag_file.write_text(yaml.safe_dump(no_canon_dag), encoding="utf-8")
    res_no_canon = verify_stage("M0", repo_root=tmp_path, dag_path=dag_file, python_executable=sys.executable)
    assert res_no_canon.passed is False
    assert any("canonical_name" in e for e in res_no_canon.errors)

    # 2. Missing declared canonical_name fails even when companion test passes
    with_canon_dag = {
        "schema_version": "2.7.0",
        "tests": {
            1: {
                "id": 1,
                "canonical_name": "test_required_canonical_entry",
                "path": "tests/test_missing_canon.py",
                "owner_stage": "M0",
            }
        },
        "stages": {"M0": {"depends_on": [], "required_tests": [1]}},
    }
    dag_file.write_text(yaml.safe_dump(with_canon_dag), encoding="utf-8")
    res_missing = verify_stage("M0", repo_root=tmp_path, dag_path=dag_file, python_executable=sys.executable)
    assert res_missing.passed is False
    assert any("test_required_canonical_entry" in m for m in res_missing.missing_canonical_tests)

    # 3. Stale JUnit XML MUST be unlinked before running pytest so pre-collection failure reports 0 passed (NEVER stale counts)
    stale_xml = tmp_path / "artifacts" / "audit_logs" / "junit_stage_M0.xml"
    stale_xml.parent.mkdir(parents=True, exist_ok=True)
    stale_xml.write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0">'
        '<testcase file="tests/test_missing_canon.py" name="test_required_canonical_entry"/>'
        "</testsuite>\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "conftest.py").write_text("raise RuntimeError('pre-collection boom')\n", encoding="utf-8")
    res_precoll = verify_stage("M0", repo_root=tmp_path, dag_path=dag_file, python_executable=sys.executable)
    assert res_precoll.passed is False
    assert res_precoll.passed_tests == 0
    assert res_precoll.total_tests == 0
    (tmp_path / "tests" / "conftest.py").unlink()

    # 4. Runtime SKIPPED rejection
    runtime_skip_test = tmp_path / "tests" / "test_runtime_skip.py"
    runtime_skip_test.write_text(
        "import pytest\n"
        "def test_required_canonical_entry():\n"
        "    cond = len('ab') == 2\n"
        "    if cond:\n"
        "        pytest.skip('conditional skip')\n"
        "    assert cond is True\n",
        encoding="utf-8",
    )
    with_canon_dag["tests"][1]["path"] = "tests/test_runtime_skip.py"
    dag_file.write_text(yaml.safe_dump(with_canon_dag), encoding="utf-8")
    res_skip = verify_stage("M0", repo_root=tmp_path, dag_path=dag_file, python_executable=sys.executable)
    assert res_skip.passed is False
    assert res_skip.skipped_tests == 1

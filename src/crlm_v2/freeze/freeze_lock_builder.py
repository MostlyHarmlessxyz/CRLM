"""M5 Cryptographic Freeze Lock Builder (`artifacts/m5/FREEZE_LOCK.json`).

Implements V2.7 Master Specification §4.1, Part 05 §2, and exact `firewall.validate_freeze_lock()` contract:
1. Enforces active `M5_FREEZE` OS sandbox (`assert_stage_sandbox_active("M5_FREEZE")`) before issuing
   the canonical freeze lock (`allow_synthetic_test_fixture=True` is strictly barred on the real repo root!).
2. Enforces explicit 15-test `M5_FREEZE` acceptance gate (`Tests 1..14, 16`: `passed == True`,
   `passed_tests == total_tests >= 15`, `failed == error == skipped == 0`, `pytest_returncode == 0`,
   `missing_canonical_tests == []`, `missing_files == []`, `placeholder_findings == []`,
   `zero_collected_files == []`).
3. Opens and validates ALL 5 mandatory M5 deliverables before lock issuance:
     - `artifacts/m5/m5_stage_verification.json`
     - `artifacts/m5/nominated_candidates.json` (preserves legitimate `M_cand == 0` empty biological family)
     - `artifacts/m5/frozen_lr_family.json`
     - `artifacts/m5/deployed_models_manifest.json` (reconciles all 48 canonical deployment combinations
       `2 protocols x 2 representations x 4 arms x 3 lineages`, distinguishing specified statistical
       abstentions from failed/missing fits and verifying every `"OK"` bundle on disk!)
     - `artifacts/m5/power_simulation_2d.json` (reconciles full 48+ scenario grid & `m_cand_primary == m_cand`)
4. Cryptographically binds upstream gating inputs (`external_feasibility_gate.json`, `gate_axis_g_gate.txt`,
   `frozen_lineage_gate.yaml`, `frozen_subpop_gates.yaml`, `static_exposure_ledger.json`, `datasets_v2.yaml`)
   into `frozen_artifact_sha256` so M6 unsealing detects ANY post-freeze tampering!
5. Validates all write paths via `validate_path_access` BEFORE `mkdir()`, writes `FREEZE_LOCK.json` via
   `guarded_open`, and self-verifies via `firewall.validate_freeze_lock(repo_root)`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from crlm_v2.biology.subpop_spec import CANONICAL_LINEAGES
from crlm_v2.cli.predict_cli import load_predictor_bundle
from crlm_v2.freeze.power_simulator_2d import DEFAULT_N_POWER_SIMS
from crlm_v2.infra.firewall import (
    M5_REQUIRED_FROZEN_ARTIFACTS,
    M5_REQUIRED_TEST_IDS,
    guarded_open,
    validate_freeze_lock,
    validate_path_access,
)
from crlm_v2.infra.sandbox_runner import assert_stage_sandbox_active
from crlm_v2.infra.provenance import ProvenanceDAG
from crlm_v2.infra.stage_verifier import verify_stage
from crlm_v2.models.fit_operator import MODEL_STATUS_DEGENERATE, MODEL_STATUS_OK


_MODULE_REAL_REPO_ROOT = Path(__file__).resolve().parents[3]

CANONICAL_M5_PROTOCOLS: Tuple[str, ...] = ("JointDev", "Dev245")
CANONICAL_M5_REPRESENTATIONS: Tuple[str, ...] = ("PCA-32", "scGPT-512")
CANONICAL_M5_MODEL_ARMS: Tuple[str, ...] = (
    "PairedBgMIL",
    "Paired-ABMIL",
    "Paired-ABMIL-MatchedBgAblation",
    "MeanPool-Linear",
)
ALLOWED_STATISTICAL_ABSTENTION_STATUSES = frozenset(
    {
        MODEL_STATUS_DEGENERATE,
        "ABSTAIN_INSUFFICIENT_DUAL_CLASS_TRAIN",
        "SKIPPED_UPSTREAM_PAIREDBGMIL_DEGENERATE",
    }
)
REQUIRED_POWER_SCENARIO_PROB_KEYS: Tuple[str, ...] = (
    "analytical_p_f2_estimable",
    "empirical_p_f2_estimable",
    "p_dual_source_positive_means",
    "p_f1_raw_pass",
    "p_f1_holm_m1_pass",
    "p_f1_holm_m2_pass",
    "p_f1_holm_m3_pass",
    "p_f1_holm_primary_pass",
    "p_family_any_level1_m1",
    "p_family_any_level1_m2",
    "p_family_any_level1_m3",
    "p_family_any_level1_primary",
    "p_f1_first_rank_bound_m2",
    "p_f1_first_rank_bound_m3",
    "p_f2_pass_unconditional",
    "p_joint_level1_m1",
    "p_joint_level1_m2",
    "p_joint_level1_m3",
    "p_joint_level1_primary",
)
REQUIRED_POWER_SCENARIO_MEAN_KEYS: Tuple[str, ...] = (
    "mean_surviving_pairs",
    "mean_surviving_quartets",
)
M5_BOUND_GATING_REL_PATHS: Tuple[str, ...] = (
    "artifacts/m0/external_feasibility_gate.json",
    "configs/gate_axis_g_gate.txt",
    "configs/frozen_lineage_gate.yaml",
    "configs/frozen_subpop_gates.yaml",
    "configs/static_exposure_ledger.json",
    "configs/datasets_v2.yaml",
)


def _sha256_guarded(path: Path, *, stage: str, repo_root: Path) -> str:
    h = hashlib.sha256()
    with guarded_open(path, "rb", stage=stage, repo_root=repo_root, compute_sha256=False) as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_m5_stage_report_dict(report: Mapping[str, Any]) -> None:
    """Validate an M5_FREEZE `StageVerificationResult.to_dict()` payload against exact firewall rules."""
    total_tests = report.get("total_tests")
    passed_tests = report.get("passed_tests")
    req_ids = report.get("required_test_ids", [])

    if (
        report.get("stage") != "M5_FREEZE"
        or report.get("passed") is not True
        or not isinstance(total_tests, int)
        or isinstance(total_tests, bool)
        or not isinstance(passed_tests, int)
        or isinstance(passed_tests, bool)
        or total_tests < len(M5_REQUIRED_TEST_IDS)
        or passed_tests != total_tests
        or report.get("failed_tests") != 0
        or report.get("error_tests") != 0
        or report.get("skipped_tests") != 0
        or report.get("pytest_returncode") != 0
        or not isinstance(report.get("missing_canonical_tests"), list)
        or len(report.get("missing_canonical_tests", [])) != 0
        or not isinstance(report.get("missing_files", []), list)
        or len(report.get("missing_files", [])) != 0
        or not isinstance(report.get("placeholder_findings", []), list)
        or len(report.get("placeholder_findings", [])) != 0
        or not isinstance(report.get("zero_collected_files", []), list)
        or len(report.get("zero_collected_files", [])) != 0
        or sorted(int(x) for x in req_ids) != M5_REQUIRED_TEST_IDS
    ):
        raise ValueError(
            "M5_FREEZE stage verification report failed strict 15-test passing contract "
            f"(stage={report.get('stage')!r}, passed={report.get('passed')!r}, "
            f"passed_tests={passed_tests!r}/{total_tests!r}, rc={report.get('pytest_returncode')!r})."
        )


def verify_m5_deployed_models_manifest(
    models_manifest: Mapping[str, Any],
    *,
    repo_root: Path,
    require_canonical_48: bool = True,
    stage: str = "M5_FREEZE",
) -> None:
    """Reconcile M5 deployed model combinations, serialized PredictorT bundles, and abstention legitimacy."""
    root = repo_root.resolve()
    bundles = models_manifest.get("bundles")
    if not isinstance(bundles, list) or len(bundles) == 0:
        raise ValueError("M5 deployed_models_manifest.json has empty or invalid 'bundles'; refusing FREEZE_LOCK!")

    if require_canonical_48:
        exp_protos = CANONICAL_M5_PROTOCOLS
        exp_reps = CANONICAL_M5_REPRESENTATIONS
        exp_arms = CANONICAL_M5_MODEL_ARMS
        if (
            tuple(models_manifest.get("protocols", ())) != exp_protos
            or tuple(models_manifest.get("representations", ())) != exp_reps
            or tuple(models_manifest.get("model_arms", ())) != exp_arms
        ):
            raise ValueError(
                "Canonical M5 deployed_models_manifest.json must declare exact protocols=('JointDev','Dev245'), "
                "representations=('PCA-32','scGPT-512'), and all 4 canonical model arms."
            )
    else:
        exp_protos = tuple(str(x) for x in models_manifest.get("protocols", ()))
        exp_reps = tuple(str(x) for x in models_manifest.get("representations", ()))
        exp_arms = tuple(str(x) for x in models_manifest.get("model_arms", ()))
        if not exp_protos or not exp_reps or not exp_arms:
            raise ValueError("M5 deployed_models_manifest.json must declare non-empty protocols, representations, and model_arms.")

    expected_slots = {
        (p, r, a, lin)
        for p in exp_protos
        for r in exp_reps
        for a in exp_arms
        for lin in CANONICAL_LINEAGES
    }
    seen_slots: Dict[Tuple[str, str, str, str], Mapping[str, Any]] = {}
    for entry in bundles:
        if not isinstance(entry, Mapping):
            raise ValueError("Invalid non-mapping bundle entry in deployed_models_manifest.json.")
        slot = (
            str(entry.get("protocol", "")),
            str(entry.get("representation", "")),
            str(entry.get("model_name", "")),
            str(entry.get("lineage", "")),
        )
        if slot in seen_slots:
            raise ValueError(f"Duplicate deployment slot in deployed_models_manifest.json: {slot}")
        seen_slots[slot] = entry

    missing_slots = sorted(expected_slots - set(seen_slots.keys()))
    extra_slots = sorted(set(seen_slots.keys()) - expected_slots)
    if missing_slots or extra_slots:
        raise ValueError(
            f"M5 deployment slot mismatch: missing={missing_slots[:5]} (n={len(missing_slots)}), "
            f"extra={extra_slots[:5]} (n={len(extra_slots)})."
        )

    models_base = (root / "artifacts" / "m5" / "deployed_models").resolve()
    seen_bundle_dirs: set[Path] = set()
    n_ok = 0
    for slot, entry in sorted(seen_slots.items()):
        proto, rep, arm, lin = slot
        st = str(entry.get("status", ""))
        if st == MODEL_STATUS_OK:
            n_ok += 1
            rel_dir_s = str(entry.get("bundle_rel_dir", ""))
            rel_man_s = str(entry.get("bundle_manifest_rel_path", ""))
            rel_dir = Path(rel_dir_s)
            rel_man = Path(rel_man_s)
            if (
                not rel_dir_s
                or not rel_man_s
                or rel_dir.is_absolute()
                or rel_man.is_absolute()
                or ".." in rel_dir.parts
                or ".." in rel_man.parts
            ):
                raise ValueError(f"Invalid or escaping bundle path in deployed_models_manifest.json for {slot}")
            bdir = (root / rel_dir).resolve()
            bman = (root / rel_man).resolve()
            if not bdir.is_relative_to(models_base) or bman != (bdir / "bundle_manifest.json"):
                raise ValueError(f"Bundle path invalid or escapes artifacts/m5/deployed_models for {slot}: {bdir}")
            if bdir in seen_bundle_dirs:
                raise ValueError(
                    f"Duplicate bundle_rel_dir shared across multiple deployment slots on {slot}: {bdir}"
                )
            seen_bundle_dirs.add(bdir)
            if not bdir.is_dir() or not bman.is_file():
                raise FileNotFoundError(f"Deployed model bundle missing on disk for {slot}: {bman}")
            tau0 = float(entry.get("tau_raw_0", float("nan")))
            tau75 = float(entry.get("tau_raw_sens75", float("nan")))
            if tau0 != 0.0 or not math.isfinite(tau75):
                raise ValueError(f"Invalid frozen thresholds on {slot}: tau_raw_0={tau0!r}, tau_raw_sens75={tau75!r}")

            # Actually load and cryptographically verify the serialized PredictorT & its 5 members!
            pred, b_manifest = load_predictor_bundle(bdir, stage=stage, repo_root=root)
            expected_arch = "Paired-ABMIL" if arm == "Paired-ABMIL-MatchedBgAblation" else arm
            if (
                not pred.is_evaluable
                or pred.status != MODEL_STATUS_OK
                or pred.platt is None
                or pred.gamma_star is None
                or len(pred.members) != 5
            ):
                raise ValueError(
                    f"Loaded bundle for {slot} at {bdir} is non-evaluable or missing 5 inner-fold members "
                    f"(status={pred.status!r}, n_members={len(pred.members)})!"
                )
            if pred.model_name != expected_arch:
                raise ValueError(
                    f"Loaded bundle architecture mismatch for {slot}: got {pred.model_name!r}, expected {expected_arch!r}!"
                )
            if str(b_manifest.get("lineage", "")) != lin:
                raise ValueError(
                    f"Loaded bundle lineage mismatch for {slot}: got {b_manifest.get('lineage')!r}, expected {lin!r}!"
                )
            if pred.representation != rep or str(b_manifest.get("representation", "")) != rep:
                raise ValueError(
                    f"Loaded bundle representation mismatch for {slot}: got {pred.representation!r}, expected {rep!r}!"
                )
            b_dep_arm = b_manifest.get("deployment_arm_name")
            if b_dep_arm is not None and str(b_dep_arm) != arm:
                raise ValueError(
                    f"Loaded bundle deployment_arm_name mismatch for {slot}: got {b_dep_arm!r}, expected {arm!r}!"
                )
            if rep == "PCA-32" and any(mem.pca_encoder is None for mem in pred.members):
                raise ValueError(f"PCA-32 bundle for {slot} at {bdir} is missing per-member FoldPCAEncoder!")
            if arm == "Paired-ABMIL-MatchedBgAblation":
                if (
                    abs(float(pred.gamma_star.lambda_shift)) > 1e-12
                    or abs(float(pred.gamma_star.lambda_hinge)) > 1e-12
                    or abs(float(pred.gamma_star.lambda_excess)) > 1e-12
                ):
                    raise ValueError(
                        f"MatchedBgAblation bundle on {slot} has non-zero background penalties: {pred.gamma_star}!"
                    )
            entry_sha = entry.get("predictor_sha256")
            if entry_sha is not None and str(entry_sha) != pred.predictor_sha256():
                raise ValueError(
                    f"Outer manifest predictor_sha256 mismatch on {slot}: {entry_sha!r} != {pred.predictor_sha256()!r}!"
                )
            if abs(float(pred.tau_raw_0) - tau0) > 1e-12 or abs(float(pred.tau_raw_sens75) - tau75) > 1e-9:
                raise ValueError(
                    f"Outer manifest threshold drift vs serialized bundle on {slot}: "
                    f"outer=({tau0}, {tau75}) vs bundle=({pred.tau_raw_0}, {pred.tau_raw_sens75})!"
                )
        elif st in ALLOWED_STATISTICAL_ABSTENTION_STATUSES:
            if st == "SKIPPED_UPSTREAM_PAIREDBGMIL_DEGENERATE":
                bg_st = str(seen_slots[(proto, rep, "PairedBgMIL", lin)].get("status", ""))
                if bg_st == MODEL_STATUS_OK:
                    raise ValueError(
                        f"MatchedBgAblation marked SKIPPED_UPSTREAM_PAIREDBGMIL_DEGENERATE on {slot} while PairedBgMIL is OK!"
                    )
        else:
            raise ValueError(
                f"Failed or unrecognized deployment status {st!r} on {slot}; refusing to issue FREEZE_LOCK!"
            )

    if n_ok == 0:
        raise ValueError("Zero evaluable ('OK') deployed models in deployed_models_manifest.json; refusing FREEZE_LOCK!")


def verify_m5_power_simulation_report(
    power_obj: Mapping[str, Any],
    *,
    expected_m_cand: int,
    require_full_protocol_grid: bool = True,
) -> None:
    """Validate M5 `power_simulation_2d.json` simulation count, calculated outcomes, and grid completeness."""
    scenarios = power_obj.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) == 0:
        raise ValueError("M5 power_simulation_2d.json has empty or invalid 'scenarios'; refusing FREEZE_LOCK!")

    n_sims_top = power_obj.get("n_simulations")
    if not isinstance(n_sims_top, int) or isinstance(n_sims_top, bool) or n_sims_top < 1:
        raise ValueError(f"M5 power_simulation_2d.json has invalid n_simulations={n_sims_top!r}!")
    if require_full_protocol_grid and n_sims_top != DEFAULT_N_POWER_SIMS:
        raise ValueError(
            f"Canonical M5 power_simulation_2d.json requires n_simulations == {DEFAULT_N_POWER_SIMS}, got {n_sims_top}!"
        )

    m_prim = power_obj.get("m_cand_primary")
    if not isinstance(m_prim, int) or isinstance(m_prim, bool) or m_prim != int(expected_m_cand):
        raise ValueError(
            f"M5 power_simulation_2d.json m_cand_primary={m_prim!r} != nominated m_cand={expected_m_cand}!"
        )

    for idx_s, sc in enumerate(scenarios):
        if not isinstance(sc, Mapping):
            raise ValueError(f"Invalid non-mapping scenario at index {idx_s} in power_simulation_2d.json!")
        sc_sims = sc.get("n_sims")
        if not isinstance(sc_sims, int) or isinstance(sc_sims, bool) or sc_sims != n_sims_top:
            raise ValueError(
                f"Scenario {idx_s} n_sims={sc_sims!r} does not match top-level n_simulations={n_sims_top}!"
            )
        if sc.get("m_cand_primary") != int(expected_m_cand):
            raise ValueError(
                f"Scenario {idx_s} m_cand_primary={sc.get('m_cand_primary')!r} != expected {expected_m_cand}!"
            )
        for pk in REQUIRED_POWER_SCENARIO_PROB_KEYS:
            val = sc.get(pk)
            if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Scenario {idx_s} missing required calculated power outcome '{pk}' (got {val!r})!")
            fval = float(val)
            if not math.isfinite(fval) or fval < -1e-9 or fval > 1.0 + 1e-9:
                raise ValueError(f"Scenario {idx_s} outcome '{pk}'={fval!r} is non-finite or out of [0, 1]!")
        for mk in REQUIRED_POWER_SCENARIO_MEAN_KEYS:
            val = sc.get(mk)
            if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Scenario {idx_s} missing or non-finite '{mk}'={val!r}!")

    if require_full_protocol_grid:
        req_combos = {
            (dist, dt_v, dnr_v, rho_v, eta_v)
            for dist in ("bivariate_normal", "right_skewed_lognormal")
            for dt_v in (0.8, 1.0, 1.5)
            for dnr_v in (0.0, 0.25)
            for rho_v in (0.0, 0.3)
            for eta_v in (0.10, 0.20)
        }
        seen_grid = set()
        for sc in scenarios:
            if str(sc.get("eta_source", "")) == "protocol_grid":
                seen_grid.add(
                    (
                        str(sc.get("distribution", "")),
                        round(float(sc.get("delta_t", -1.0)), 4),
                        round(float(sc.get("delta_n_ratio", -1.0)), 4),
                        round(float(sc.get("rho", -9.0)), 4),
                        round(float(sc.get("eta", -1.0)), 4),
                    )
                )
        missing_grid = sorted(req_combos - seen_grid)
        if missing_grid:
            raise ValueError(
                f"M5 power_simulation_2d.json missing {len(missing_grid)} protocol-grid scenarios (e.g. {missing_grid[0]})!"
            )


def collect_m5_frozen_digests(
    repo_root: Path,
    *,
    extra_frozen_paths: Iterable[Path] = (),
    include_deployed_models_tree: bool = True,
    include_bound_gating_inputs: bool = True,
    require_bound_gating_inputs: bool = True,
    stage: str = "M5_FREEZE",
) -> Dict[str, str]:
    """Compute SHA-256 digests for all 5 mandatory M5 deliverables + model tree + upstream gating configs."""
    root = repo_root.resolve()
    rel_paths: set[str] = set(M5_REQUIRED_FROZEN_ARTIFACTS)

    if include_bound_gating_inputs:
        for g_rel in M5_BOUND_GATING_REL_PATHS:
            gp = (root / g_rel).resolve()
            if gp.is_file():
                rel_paths.add(g_rel)
            elif require_bound_gating_inputs:
                raise FileNotFoundError(f"Mandatory upstream gating file missing before FREEZE_LOCK: '{g_rel}' ({gp})")

    for ep in extra_frozen_paths:
        abs_p = Path(ep).resolve()
        if not abs_p.is_file():
            raise FileNotFoundError(f"Extra M5 frozen artifact missing on disk: {abs_p}")
        if not abs_p.is_relative_to(root):
            raise ValueError(f"Extra M5 frozen artifact escapes repo_root={root}: {abs_p}")
        rel_p = abs_p.relative_to(root).as_posix()
        if rel_p != "artifacts/m5/FREEZE_LOCK.json":
            rel_paths.add(rel_p)

    if include_deployed_models_tree:
        models_dir = (root / "artifacts" / "m5" / "deployed_models").resolve()
        if models_dir.is_dir():
            for fp in sorted(models_dir.rglob("*")):
                if fp.is_file() and not fp.name.startswith("."):
                    rel_paths.add(fp.relative_to(root).as_posix())

    digests: Dict[str, str] = {}
    for rel_p in sorted(rel_paths):
        abs_p = (root / rel_p).resolve()
        if not abs_p.is_file():
            raise FileNotFoundError(f"Mandatory M5 frozen artifact missing on disk: '{rel_p}' ({abs_p})")
        digests[rel_p] = _sha256_guarded(abs_p, stage=stage, repo_root=root)
    return digests


def verify_m6_unsealing_bound_inputs(
    repo_root: Path,
    freeze_lock_payload: Mapping[str, Any],
    *,
    stage: str = "M6",
    require_all_canonical_gating_files: bool = True,
) -> None:
    """Verify at M6 unsealing that M0 identity gate and frozen gate configs match `FREEZE_LOCK.json`."""
    root = repo_root.resolve()
    digests = freeze_lock_payload.get("frozen_artifact_sha256", {})
    if not isinstance(digests, Mapping):
        raise ValueError("Invalid frozen_artifact_sha256 in FREEZE_LOCK.json.")
    for rel_p in M5_BOUND_GATING_REL_PATHS:
        abs_p = (root / rel_p).resolve()
        if rel_p in digests:
            if not abs_p.is_file():
                raise FileNotFoundError(f"Bound gating file missing at M6 unsealing: {rel_p}")
            act_sha = _sha256_guarded(abs_p, stage=stage, repo_root=root)
            if act_sha != str(digests[rel_p]):
                raise ValueError(
                    f"POST-FREEZE GATING CONFIG TAMPER DETECTED on '{rel_p}': "
                    f"actual={act_sha} != freeze_lock={digests[rel_p]}"
                )
        elif require_all_canonical_gating_files:
            raise ValueError(
                f"Canonical M6 unsealing requires '{rel_p}' to be cryptographically bound in FREEZE_LOCK.json!"
            )


@dataclass(frozen=True)
class FreezeLockResult:
    """Verified cryptographic M5 freeze lock payload and disk location."""

    lock_path: Path
    lock_sha256: str
    payload: Dict[str, Any]
    n_frozen_artifacts: int


def build_and_verify_freeze_lock(
    repo_root: Path,
    *,
    run_live_verify_stage: bool = True,
    stage: str = "M5_FREEZE",
    extra_frozen_paths: Sequence[Path] = (),
    include_deployed_models_tree: bool = True,
    extra_metadata: Optional[Mapping[str, Any]] = None,
    python_executable: Optional[str] = None,
    allow_synthetic_test_fixture: bool = False,
    provenance_inputs: Sequence[Path] = (),
) -> FreezeLockResult:
    """Enforce M5 sandbox + 15-test gate + manifest reconciliation, emit & validate `artifacts/m5/FREEZE_LOCK.json`."""
    if stage != "M5_FREEZE":
        raise ValueError(f"FREEZE_LOCK.json can only be issued in stage 'M5_FREEZE', got {stage!r}")
    root = repo_root.resolve()

    if allow_synthetic_test_fixture and root == _MODULE_REAL_REPO_ROOT:
        raise ValueError("allow_synthetic_test_fixture=True is strictly forbidden on the canonical repository root!")

    if not allow_synthetic_test_fixture:
        assert_stage_sandbox_active("M5_FREEZE", repo_root=root)

    m5_dir = root / "artifacts" / "m5"
    verif_path = m5_dir / "m5_stage_verification.json"
    lock_path = m5_dir / "FREEZE_LOCK.json"

    # Validate write destinations BEFORE creating any directory!
    if run_live_verify_stage:
        validate_path_access(verif_path, stage=stage, mode="wb", repo_root=root)
    validate_path_access(lock_path, stage=stage, mode="wb", repo_root=root)
    m5_dir.mkdir(parents=True, exist_ok=True)

    if run_live_verify_stage:
        v_res = verify_stage(
            "M5_FREEZE",
            repo_root=root,
            python_executable=python_executable,
            report_path=None,
        )
        verif_dict = v_res.to_dict()
        with guarded_open(verif_path, "w", stage=stage, repo_root=root, encoding="utf-8") as fh:
            json.dump(verif_dict, fh, indent=2, sort_keys=True)
            fh.write("\n")
    else:
        if not verif_path.is_file():
            raise FileNotFoundError(
                f"M5 stage verification report missing at '{verif_path}' (run_live_verify_stage=False)."
            )
        with guarded_open(verif_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
            verif_dict = json.loads(fh.read().decode("utf-8"))

    verify_m5_stage_report_dict(verif_dict)

    cand_path = root / "artifacts" / "m5" / "nominated_candidates.json"
    lr_path = root / "artifacts" / "m5" / "frozen_lr_family.json"
    models_path = root / "artifacts" / "m5" / "deployed_models_manifest.json"
    power_path = root / "artifacts" / "m5" / "power_simulation_2d.json"

    for req_p in (cand_path, lr_path, models_path, power_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Mandatory M5 deliverable missing before FREEZE_LOCK issuance: {req_p}")

    with guarded_open(cand_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        cand_obj = json.loads(fh.read().decode("utf-8"))
    with guarded_open(lr_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        lr_obj = json.loads(fh.read().decode("utf-8"))
    with guarded_open(models_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        models_obj = json.loads(fh.read().decode("utf-8"))
    with guarded_open(power_path, "rb", stage=stage, repo_root=root, compute_sha256=True) as fh:
        power_obj = json.loads(fh.read().decode("utf-8"))

    cands_list = cand_obj.get("candidates")
    axes_list = lr_obj.get("axes")
    if not isinstance(cands_list, list) or len(cands_list) > 3:
        raise ValueError("Invalid nominated_candidates.json 'candidates' list (must have 0..3 items).")
    if not isinstance(axes_list, list) or len(axes_list) > 30:
        raise ValueError("Invalid frozen_lr_family.json 'axes' list (must have 0..30 items).")
    if len(cands_list) == 0 and len(axes_list) != 0:
        raise ValueError("When M_cand == 0, frozen_lr_family.json MUST be empty (0 axes)!")

    verify_m5_deployed_models_manifest(
        models_obj,
        repo_root=root,
        require_canonical_48=not allow_synthetic_test_fixture,
    )
    verify_m5_power_simulation_report(
        power_obj,
        expected_m_cand=len(cands_list),
        require_full_protocol_grid=not allow_synthetic_test_fixture,
    )

    digests = collect_m5_frozen_digests(
        root,
        extra_frozen_paths=extra_frozen_paths,
        include_deployed_models_tree=include_deployed_models_tree,
        include_bound_gating_inputs=True,
        require_bound_gating_inputs=not allow_synthetic_test_fixture,
        stage=stage,
    )

    payload: Dict[str, Any] = {
        "schema_version": "2.7.0",
        "stage": "M5_FREEZE",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "stage_verification_passed": True,
        "required_test_ids": list(M5_REQUIRED_TEST_IDS),
        "m5_verification_summary": {
            "total_tests": int(verif_dict["total_tests"]),
            "passed_tests": int(verif_dict["passed_tests"]),
            "failed_tests": int(verif_dict["failed_tests"]),
            "error_tests": int(verif_dict["error_tests"]),
            "skipped_tests": int(verif_dict["skipped_tests"]),
            "pytest_returncode": int(verif_dict["pytest_returncode"]),
        },
        "m_cand": len(cands_list),
        "n_frozen_lr_axes": len(axes_list),
        "n_deployed_bundles_total": len(models_obj["bundles"]),
        "n_deployed_bundles_ok": sum(1 for b in models_obj["bundles"] if b.get("status") == "OK"),
        "frozen_artifact_sha256": digests,
    }
    if extra_metadata:
        payload["freeze_metadata"] = dict(extra_metadata)

    pending = lock_path.with_name(".FREEZE_LOCK.json.pending")
    try:
        with guarded_open(pending, "w", stage=stage, repo_root=root, encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        lock_sha = _sha256_guarded(pending, stage=stage, repo_root=root)
        if not allow_synthetic_test_fixture:
            dag = ProvenanceDAG(root)
            dag.record_artifact(
                lock_path,
                stage=stage,
                producer="scripts/m5_freeze_models_and_candidates.py",
                inputs=provenance_inputs or (verif_path, cand_path, lr_path, models_path, power_path),
                metadata={"lock_sha256": lock_sha},
                staged_path=pending,
            )
            dag.save()
        pending.replace(lock_path)
    finally:
        pending.unlink(missing_ok=True)

    validated = validate_freeze_lock(root)

    return FreezeLockResult(
        lock_path=lock_path,
        lock_sha256=lock_sha,
        payload=validated,
        n_frozen_artifacts=len(digests),
    )


__all__ = [
    "ALLOWED_STATISTICAL_ABSTENTION_STATUSES",
    "CANONICAL_M5_MODEL_ARMS",
    "CANONICAL_M5_PROTOCOLS",
    "CANONICAL_M5_REPRESENTATIONS",
    "FreezeLockResult",
    "M5_BOUND_GATING_REL_PATHS",
    "build_and_verify_freeze_lock",
    "collect_m5_frozen_digests",
    "verify_m5_deployed_models_manifest",
    "verify_m5_power_simulation_report",
    "verify_m5_stage_report_dict",
    "verify_m6_unsealing_bound_inputs",
]

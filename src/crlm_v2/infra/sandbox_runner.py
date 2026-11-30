"""OS-level read isolation sandbox using bubblewrap (bwrap) with strict permission fallback.

Implements Part 01 §2.1:
- In M0..M5 stages, mounts ONLY allowlisted repo directories (src, configs, scripts, tests, docs,
  pyproject.toml, .venv-v2, data/raw/dev read-only; artifacts read-write) inside a private mount
  namespace where data/raw/vault_external/, ~/.cache/crlm*, and .git/ DO NOT EXIST at the kernel VFS layer.
- In M6, requires strict FREEZE_LOCK.json verification and mounts ONLY M6-allowed external cohorts
  (keeping spatial cohort GSE335552 unmounted until M7/M8 per static_exposure_ledger.json).
- Redirects HOME, XDG_CACHE_HOME, TORCH_HOME, HF_HOME, NUMBA_CACHE_DIR, MPLCONFIGDIR to <repo>/artifacts/v2_cache/.
- If bwrap is unavailable, refuses permission-fallback execution unless explicitly opted in
  (`allow_permission_fallback=True` or `force_permission_fallback=True`), AND enforces:
  - M0..M5: `vault_external/` has NEITHER R_OK NOR X_OK (closing 0o111 traverse-only bypass),
  - M6: verified `FREEZE_LOCK.json` AND `vault_external/GSE335552` has NEITHER R_OK NOR X_OK,
  - Host `~/.cache/crlm*` and `.git` accessibility warning/guard + redirected `HOME`.
- Provides `assert_stage_sandbox_active(stage)` for M1-M8 scripts to verify active isolation at startup.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from crlm_v2.infra.firewall import (
    ALL_VALID_STAGES,
    DEV_ONLY_STAGES,
    EXTERNAL_M6_STAGES,
    EXTERNAL_UNSEALED_STAGES,
    FirewallViolationError,
    M6_ALLOWED_EXTERNAL_COHORTS,
    M7_ONLY_EXTERNAL_COHORTS,
    POST_FREEZE_ARTIFACT_DIRS,
    validate_freeze_lock,
)


class SandboxIsolationError(RuntimeError):
    """Raised when OS-level isolation cannot be established safely."""


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def is_bwrap_functional(bwrap_bin: Optional[str] = None) -> tuple[bool, str]:
    """Probe whether bubblewrap (`bwrap`) can create a working user/mount namespace."""
    exe = bwrap_bin or shutil.which("bwrap")
    if not exe:
        return False, "bwrap binary not found on PATH"
    try:
        proc = subprocess.run(
            [
                exe,
                "--unshare-pid",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return True, exe
        return False, f"bwrap probe failed (rc={proc.returncode}): {proc.stderr.strip()}"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"bwrap probe exception: {exc}"


def verify_vault_permission_fallback(vault_dir: Path) -> None:
    """Strict OS-permission fallback check when bwrap is unavailable.

    Refuses to run unless `vault_dir` either does not exist OR has NEITHER read (R_OK)
    NOR execute/traverse (X_OK) access for the current UID (preventing 0o111 traversal bypass).
    """
    if not vault_dir.exists():
        return
    readable = os.access(vault_dir, os.R_OK)
    traversable = os.access(vault_dir, os.X_OK)
    if readable or traversable:
        mode = oct(stat.S_IMODE(vault_dir.stat().st_mode))
        raise SandboxIsolationError(
            f"bwrap unavailable and protected external path '{vault_dir}' is accessible by UID {os.getuid()} "
            f"(mode={mode}, R_OK={readable}, X_OK={traversable}). "
            f"Both read and traverse permissions must be revoked (e.g. chmod 000) when running without bwrap."
        )


def assert_stage_sandbox_active(
    stage: str,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, str]:
    """Startup guard for M1-M8 scripts asserting active OS-level sandbox isolation for `stage`.

    Raises SandboxIsolationError if invoked directly outside `crlm-v2 run-sandboxed` or if protected
    external directories remain accessible in the current process namespace.
    """
    if stage not in ALL_VALID_STAGES:
        raise SandboxIsolationError(f"Unknown stage '{stage}' in assert_stage_sandbox_active.")

    if os.environ.get("CRLM_SANDBOX_ACTIVE") != "1":
        raise SandboxIsolationError(
            f"Stage '{stage}' MUST run inside `crlm-v2 run-sandboxed --stage {stage} -- ...` "
            f"(CRLM_SANDBOX_ACTIVE != '1')."
        )

    active_stage = os.environ.get("CRLM_SANDBOX_STAGE", "")
    if active_stage != stage:
        raise SandboxIsolationError(
            f"Sandbox stage mismatch: active='{active_stage}', required='{stage}'."
        )

    root = (repo_root or Path(os.environ.get("CRLM_REPO_ROOT") or _default_repo_root())).resolve()
    mode = os.environ.get("CRLM_SANDBOX_MODE", "bwrap")
    vault_dir = root / "data" / "raw" / "vault_external"

    if stage in DEV_ONLY_STAGES:
        if mode == "bwrap":
            if vault_dir.exists():
                raise SandboxIsolationError(
                    f"bwrap isolation violated: '{vault_dir}' is visible during stage '{stage}'."
                )
            if (root / ".git").exists():
                raise SandboxIsolationError(
                    f"bwrap isolation violated: '.git' is visible during stage '{stage}'."
                )
        else:
            verify_vault_permission_fallback(vault_dir)
        for name in POST_FREEZE_ARTIFACT_DIRS:
            verify_vault_permission_fallback(root / "artifacts" / name)
    elif stage in EXTERNAL_M6_STAGES:
        _verify_valid_freeze_lock(root)
        for m7_cohort in sorted(M7_ONLY_EXTERNAL_COHORTS):
            m7_path = vault_dir / m7_cohort
            if mode == "bwrap":
                if m7_path.exists():
                    raise SandboxIsolationError(
                        f"bwrap M6 isolation violated: spatial cohort '{m7_path}' is visible in M6."
                    )
            else:
                verify_vault_permission_fallback(m7_path)
    elif stage in EXTERNAL_UNSEALED_STAGES:
        _verify_valid_freeze_lock(root)

    return {
        "stage": active_stage,
        "mode": mode,
        "repo_root": str(root),
    }


def _discover_python_runtime_binds(repo_root: Path) -> tuple[list[Path], list[tuple[str, Path]]]:
    """Identify external interpreter prefix directories and intermediate symlinks required by .venv-v2."""
    dir_binds: list[Path] = []
    symlink_binds: list[tuple[str, Path]] = []
    seen_dirs: set[Path] = set()
    seen_links: set[Path] = set()
    home_root = Path("/home")

    def _is_external_home_path(p: Path) -> bool:
        try:
            p.relative_to(home_root)
            return p != repo_root and repo_root not in p.parents
        except ValueError:
            return False

    candidates = [
        repo_root / ".venv-v2" / "bin" / "python",
        repo_root / ".venv-v2" / "bin" / "python3",
        Path(sys.executable),
    ]
    for cand in candidates:
        if not cand.exists() and not cand.is_symlink():
            continue

        cur = cand
        for _ in range(10):
            if cur.is_symlink():
                raw_target = os.readlink(cur)
                nxt = Path(raw_target) if os.path.isabs(raw_target) else (cur.parent / raw_target)
                for anc in [nxt, *nxt.parents]:
                    if anc == home_root or anc == Path("/"):
                        break
                    if anc.is_symlink() and _is_external_home_path(anc) and anc not in seen_links:
                        seen_links.add(anc)
                        symlink_binds.append((os.readlink(anc), anc))
                cur = nxt
            else:
                break

        real = cand.resolve()
        prefix = real.parent.parent
        if _is_external_home_path(prefix) and prefix not in seen_dirs:
            seen_dirs.add(prefix)
            dir_binds.append(prefix)

    return dir_binds, symlink_binds


def _prepare_cache_env(repo_root: Path, stage: str, *, mode: str) -> Dict[str, str]:
    cache_root = repo_root / "artifacts" / "v2_cache"
    sandbox_home = cache_root / "sandbox_home"
    subdirs = {
        "HOME": sandbox_home,
        "XDG_CACHE_HOME": cache_root / "xdg",
        "TORCH_HOME": cache_root / "torch",
        "HF_HOME": cache_root / "hf",
        "NUMBA_CACHE_DIR": cache_root / "numba",
        "MPLCONFIGDIR": cache_root / "matplotlib",
        "PYTEST_CACHE_DIR": cache_root / "pytest_cache",
    }
    for sub in subdirs.values():
        sub.mkdir(parents=True, exist_ok=True)
    (repo_root / "artifacts" / "audit_logs").mkdir(parents=True, exist_ok=True)

    env_map = {k: str(v) for k, v in subdirs.items()}
    env_map.update(
        {
            "CRLM_SANDBOX_ACTIVE": "1",
            "CRLM_SANDBOX_STAGE": stage,
            "CRLM_SANDBOX_MODE": mode,
            "CRLM_REPO_ROOT": str(repo_root),
            "CRLM_FIREWALL_LOG": str(repo_root / "artifacts" / "audit_logs" / "firewall_access.jsonl"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }
    )
    return env_map


def _verify_valid_freeze_lock(repo_root: Path) -> Dict[str, object]:
    try:
        return validate_freeze_lock(repo_root)
    except FirewallViolationError as exc:
        raise SandboxIsolationError(str(exc)) from exc


def build_bwrap_command(
    command: Sequence[str],
    *,
    stage: str,
    repo_root: Optional[Path] = None,
    allow_gpu: bool = True,
    bwrap_bin: Optional[str] = None,
) -> List[str]:
    """Construct the exact bubblewrap argv isolating vault_external/, ~/.cache/crlm*, and .git/."""
    if stage not in ALL_VALID_STAGES:
        raise SandboxIsolationError(f"Unsupported stage '{stage}'. Valid stages: {sorted(ALL_VALID_STAGES)}")
    if not command:
        raise SandboxIsolationError("Empty command passed to build_bwrap_command.")

    root = (repo_root or _default_repo_root()).resolve()
    exe = bwrap_bin or shutil.which("bwrap")
    if not exe:
        raise SandboxIsolationError("bwrap binary not found on PATH.")

    allow_external_mode: Optional[str] = None
    if stage in EXTERNAL_UNSEALED_STAGES:
        _verify_valid_freeze_lock(root)
        allow_external_mode = "M6_SUBSET" if stage in EXTERNAL_M6_STAGES else "M7_M8_ALL"
    elif stage not in DEV_ONLY_STAGES:
        raise SandboxIsolationError(
            f"Stage '{stage}' is not permitted in run_sandboxed; use dedicated M0 metadata audit boundary."
        )

    env_overrides = _prepare_cache_env(root, stage, mode="bwrap")

    argv: list[str] = [
        exe,
        "--unshare-pid",
        "--die-with-parent",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]

    for sys_dir in ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/opt/intel"):
        p = Path(sys_dir)
        if p.exists():
            if p.is_symlink():
                argv.extend(["--symlink", os.readlink(p), sys_dir])
            else:
                argv.extend(["--ro-bind", sys_dir, sys_dir])

    if allow_gpu and Path("/dev/dri").exists():
        argv.extend(["--dev-bind", "/dev/dri", "/dev/dri"])
        if Path("/sys").exists():
            argv.extend(["--ro-bind", "/sys", "/sys"])

    # Empty tmpfs at /home completely shadows host ~/.cache/crlm* and sibling projects
    argv.extend(["--tmpfs", "/home"])

    py_dirs, py_links = _discover_python_runtime_binds(root)
    for py_root in py_dirs:
        argv.extend(["--ro-bind", str(py_root), str(py_root)])
    for link_target, link_path in py_links:
        argv.extend(["--symlink", link_target, str(link_path)])

    # Isolated repo root mountpoint: .git and data/raw/vault_external are NOT bound in M0..M5!
    argv.extend(["--tmpfs", str(root)])

    ro_entries = [
        "pyproject.toml",
        "src",
        "configs",
        "scripts",
        "tests",
        "docs",
        ".venv-v2",
    ]
    for entry in ro_entries:
        src_path = root / entry
        if src_path.exists():
            argv.extend(["--ro-bind", str(src_path), str(src_path)])

    dev_raw = root / "data" / "raw" / "dev"
    if dev_raw.exists():
        argv.extend(["--ro-bind", str(dev_raw), str(dev_raw)])

    vault_raw = root / "data" / "raw" / "vault_external"
    if allow_external_mode == "M6_SUBSET" and vault_raw.exists():
        argv.extend(["--tmpfs", str(vault_raw)])
        for cohort_id in sorted(M6_ALLOWED_EXTERNAL_COHORTS):
            c_dir = vault_raw / cohort_id
            if c_dir.exists():
                argv.extend(["--ro-bind", str(c_dir), str(c_dir)])
    elif allow_external_mode == "M7_M8_ALL" and vault_raw.exists():
        argv.extend(["--ro-bind", str(vault_raw), str(vault_raw)])

    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    argv.extend(["--bind", str(artifacts_dir), str(artifacts_dir)])
    if stage in DEV_ONLY_STAGES:
        for name in POST_FREEZE_ARTIFACT_DIRS:
            protected = artifacts_dir / name
            if protected.is_dir():
                argv.extend(["--perms", "000", "--tmpfs", str(protected)])

    venv_bin = root / ".venv-v2" / "bin"
    clean_path = f"{venv_bin}:/usr/local/bin:/usr/bin:/bin" if venv_bin.exists() else "/usr/local/bin:/usr/bin:/bin"
    env_overrides["PATH"] = clean_path

    for key, val in sorted(env_overrides.items()):
        argv.extend(["--setenv", key, val])

    argv.extend(["--chdir", str(root), "--"])
    argv.extend(str(c) for c in command)
    return argv


def _check_host_fallback_hygiene(root: Path) -> List[str]:
    """Check host .git and legacy ~/.cache/crlm* accessibility during non-bwrap permission fallback."""
    warnings: list[str] = []
    if (root / ".git").exists() and (os.access(root / ".git", os.R_OK) or os.access(root / ".git", os.X_OK)):
        warnings.append("host .git directory remains reachable in non-bwrap fallback (guarded only by application firewall)")
    real_home = Path.home()
    cache_dir = real_home / ".cache"
    if cache_dir.is_dir():
        for entry in cache_dir.iterdir():
            if entry.name.lower().startswith("crlm") and (os.access(entry, os.R_OK) or os.access(entry, os.X_OK)):
                raise SandboxIsolationError(
                    f"Non-bwrap permission fallback refused: legacy cache '{entry}' is accessible on host. "
                    f"Revoke permissions or enable bwrap mount namespace isolation."
                )
    return warnings


def run_sandboxed(
    command: Sequence[str],
    *,
    stage: str,
    repo_root: Optional[Path] = None,
    allow_gpu: bool = True,
    capture_output: bool = False,
    check: bool = False,
    force_permission_fallback: bool = False,
    allow_permission_fallback: bool = False,
    bwrap_bin: Optional[str] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute `command` inside the OS-level bwrap sandbox (or explicitly opted-in strict permission fallback)."""
    root = (repo_root or _default_repo_root()).resolve()
    vault_dir = root / "data" / "raw" / "vault_external"

    if not force_permission_fallback:
        bwrap_ok, detail = is_bwrap_functional(bwrap_bin=bwrap_bin)
    else:
        bwrap_ok, detail = False, "forced permission fallback"

    if bwrap_ok:
        bwrap_argv = build_bwrap_command(
            command,
            stage=stage,
            repo_root=root,
            allow_gpu=allow_gpu,
            bwrap_bin=bwrap_bin,
        )
        return subprocess.run(
            bwrap_argv,
            capture_output=capture_output,
            text=True,
            check=check,
        )

    # Non-bwrap fallback MUST be explicitly opted into (or forced in unit tests) because host .git is not unmounted
    fallback_opted_in = (
        allow_permission_fallback
        or force_permission_fallback
        or os.environ.get("CRLM_ALLOW_PERMISSION_FALLBACK") == "1"
    )
    if not fallback_opted_in:
        raise SandboxIsolationError(
            f"bwrap unavailable ({detail}) and permission fallback was NOT explicitly opted in "
            f"(pass allow_permission_fallback=True or set CRLM_ALLOW_PERMISSION_FALLBACK=1 after revoking "
            f"vault permissions with chmod 000)."
        )

    if stage not in ALL_VALID_STAGES:
        raise SandboxIsolationError(f"Unsupported stage '{stage}'. Valid stages: {sorted(ALL_VALID_STAGES)}")
    if stage in DEV_ONLY_STAGES:
        verify_vault_permission_fallback(vault_dir)
        for name in POST_FREEZE_ARTIFACT_DIRS:
            verify_vault_permission_fallback(root / "artifacts" / name)
    elif stage in EXTERNAL_M6_STAGES:
        _verify_valid_freeze_lock(root)
        # Mirror bwrap M6 restriction: spatial cohort GSE335552 MUST be inaccessible (chmod 000) in M6 fallback!
        for m7_cohort in sorted(M7_ONLY_EXTERNAL_COHORTS):
            verify_vault_permission_fallback(vault_dir / m7_cohort)
    elif stage in EXTERNAL_UNSEALED_STAGES:
        _verify_valid_freeze_lock(root)
    else:
        raise SandboxIsolationError(
            f"Stage '{stage}' is not permitted in run_sandboxed; use dedicated M0 metadata audit boundary."
        )

    hygiene_warnings = _check_host_fallback_hygiene(root)

    env = os.environ.copy()
    env.update(_prepare_cache_env(root, stage, mode=f"permission_fallback ({detail})"))
    if hygiene_warnings:
        env["CRLM_SANDBOX_FALLBACK_WARNINGS"] = "; ".join(hygiene_warnings)
    return subprocess.run(
        [str(c) for c in command],
        cwd=str(root),
        env=env,
        capture_output=capture_output,
        text=True,
        check=check,
    )

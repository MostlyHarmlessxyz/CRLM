"""Deterministic RNG seed adapters (seed32 / seed64 / PCG64 / torch.Generator) and AST determinism scanner.

Implements Part 01 §2.3 exact bit-width contracts:
- derive_seed64(*tokens): first 8 bytes little-endian unsigned [0, 2**64 - 1], for numpy PCG64.
- derive_seed32(*tokens): first 4 bytes little-endian unsigned [0, 4294967295], for scikit-learn / Scrublet / K-Medoids / XGBoost.
- make_numpy_rng(*tokens): local numpy.random.Generator(PCG64(derive_seed64(...))).
- make_torch_rng(device, *tokens): local torch.Generator(device) seeded with derive_seed64(...) & ((1 << 63) - 1).
- AST scanner prohibiting Python builtin/builtins.hash() (direct or imported), global numpy.random / random
  calls (both attribute and direct `from numpy.random import permutation` style), and direct/transitive 64-bit
  seeds passed to 32-bit random_state/seed APIs including native `xgboost.train(params, ...)`.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

MASTER_SEED: int = 20260201
SEED32_MAX: int = (1 << 32) - 1  # 4294967295
SEED64_MAX: int = (1 << 64) - 1
SEED63_MASK: int = (1 << 63) - 1


def _sha256_bytes(*tokens: object, master_seed: int = MASTER_SEED) -> bytes:
    """Compute canonical SHA-256 digest over master_seed and ordered stringified tokens."""
    payload = f"{master_seed}::" + "::".join(str(t) for t in tokens)
    return hashlib.sha256(payload.encode("utf-8")).digest()


def derive_seed64(*tokens: object, master_seed: int = MASTER_SEED) -> int:
    """Return unsigned 64-bit integer in [0, 2**64 - 1] for numpy PCG64 generators."""
    return int.from_bytes(
        _sha256_bytes(*tokens, master_seed=master_seed)[:8],
        byteorder="little",
        signed=False,
    )


def derive_seed32(*tokens: object, master_seed: int = MASTER_SEED) -> int:
    """Return unsigned 32-bit integer in [0, 4294967295] (first 4 bytes little-endian).

    Required for scikit-learn (>=1.5), Scrublet, K-Medoids, and XGBoost random_state/seed parameters.
    """
    seed = int.from_bytes(
        _sha256_bytes(*tokens, master_seed=master_seed)[:4],
        byteorder="little",
        signed=False,
    )
    if not (0 <= seed <= SEED32_MAX):  # pragma: no cover - defensive invariant
        raise ValueError(f"derive_seed32 out of [0, 2**32-1] bounds: {seed}")
    return seed


def make_numpy_rng(*tokens: object, master_seed: int = MASTER_SEED) -> np.random.Generator:
    """Create an isolated numpy.random.Generator backed by PCG64 and derive_seed64."""
    return np.random.Generator(
        np.random.PCG64(derive_seed64(*tokens, master_seed=master_seed))
    )


def make_torch_rng(
    device: str,
    *tokens: object,
    master_seed: int = MASTER_SEED,
):
    """Create an isolated torch.Generator on `device` seeded with 63-bit deterministic seed."""
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(derive_seed64(*tokens, master_seed=master_seed) & SEED63_MASK)
    return gen


def configure_deterministic_fp32() -> dict[str, object]:
    """Enforce FP32 precision with TF32 disabled across PyTorch backends."""
    import torch

    state: dict[str, object] = {
        "dtype": "float32",
        "allow_tf32": False,
    }
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
        state["cuda_matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        state["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
        state["float32_matmul_precision"] = "highest"
    if hasattr(torch.backends, "mkldnn") and hasattr(torch.backends.mkldnn, "allow_tf32"):
        torch.backends.mkldnn.allow_tf32 = False
        state["mkldnn_allow_tf32"] = False
    return state


def enforce_eval_inference_mode(model, *, freeze_params: bool = False):
    """Put a PyTorch module into strict deterministic eval mode (disabling Dropout/BatchNorm updates)."""
    model.eval()
    if freeze_params:
        model.requires_grad_(False)
    return model


@dataclass(frozen=True)
class DeterminismViolation:
    file_path: str
    line_no: int
    rule_id: str
    message: str


_SEED32_ONLY_CALLABLES = frozenset(
    {
        "NMF",
        "LogisticRegression",
        "LinearSVC",
        "SVC",
        "RandomForestClassifier",
        "RandomForestRegressor",
        "ExtraTreesClassifier",
        "XGBClassifier",
        "XGBRegressor",
        "XGBRanker",
        "XGBModel",
        "Scrublet",
        "KMedoids",
        "KMeans",
        "StratifiedKFold",
        "KFold",
        "PCA",
        "TruncatedSVD",
    }
)

_SEED32_KWARGS = frozenset({"random_state", "seed"})

_SEED_CONTEXT_NAMES = frozenset(
    {
        "seed",
        "random_state",
        "rng",
        "rng_seed",
        "master_seed",
        "torch_seed",
        "np_seed",
    }
)

_RNG_CONSTRUCTOR_NAMES = frozenset(
    {
        "PCG64",
        "MT19937",
        "Philox",
        "SFC64",
        "SeedSequence",
        "RandomState",
        "default_rng",
        "manual_seed",
        "seed",
    }
)

_BANNED_GLOBAL_NP_RANDOM_METHODS = frozenset(
    {
        "seed",
        "rand",
        "randn",
        "randint",
        "random",
        "random_sample",
        "sample",
        "ranf",
        "choice",
        "shuffle",
        "permutation",
        "uniform",
        "normal",
        "standard_normal",
        "binomial",
        "poisson",
        "exponential",
        "beta",
        "gamma",
        "dirichlet",
        "multinomial",
        "multivariate_normal",
        "bytes",
        "get_state",
        "set_state",
    }
)

_BANNED_STDLIB_RANDOM_METHODS = frozenset(
    {"seed", "random", "shuffle", "randint", "choice", "choices", "sample", "uniform", "gauss", "normalvariate"}
)


def _call_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _dotted_name(node: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return ".".join(parts)


def _is_builtin_hash_call(node: ast.Call, imported_hash_aliases: set[str]) -> bool:
    if isinstance(node.func, ast.Name) and (node.func.id == "hash" or node.func.id in imported_hash_aliases):
        return True
    if _dotted_name(node.func) == "builtins.hash":
        return True
    return False


def _contains_builtin_hash_call(node: ast.AST, imported_hash_aliases: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _is_builtin_hash_call(sub, imported_hash_aliases):
            return True
    return False


def _expr_is_seed64_tainted(node: ast.AST, seed64_vars: set[str]) -> bool:
    """Detect direct derive_seed64() calls OR transitive references to seed64-tainted variables."""
    if isinstance(node, ast.Call) and _call_name(node.func) == "derive_seed32":
        return False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_name(sub.func) == "derive_seed64":
            return True
        if isinstance(sub, ast.Name) and sub.id in seed64_vars:
            return True
    return False


def _dict_expr_has_seed64_seed(
    node: ast.AST,
    seed64_vars: set[str],
    imported_hash_aliases: set[str],
) -> Optional[str]:
    """Inspect a dict literal or dict(...) call for a 'seed'/'random_state' entry that is seed64-tainted or hash()."""
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in _SEED32_KWARGS:
                if _contains_builtin_hash_call(v, imported_hash_aliases):
                    return "BANNED_BUILTIN_HASH_SEED"
                if _expr_is_seed64_tainted(v, seed64_vars):
                    return "SEED64_PASSED_TO_SEED32_API"
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        for kw in node.keywords:
            if kw.arg in _SEED32_KWARGS:
                if _contains_builtin_hash_call(kw.value, imported_hash_aliases):
                    return "BANNED_BUILTIN_HASH_SEED"
                if _expr_is_seed64_tainted(kw.value, seed64_vars):
                    return "SEED64_PASSED_TO_SEED32_API"
    return None


class _DeterminismASTVisitor(ast.NodeVisitor):
    def __init__(self, file_path: str, *, ban_all_builtin_hash: bool = True) -> None:
        self.file_path = file_path
        self.ban_all_builtin_hash = ban_all_builtin_hash
        self.violations: list[DeterminismViolation] = []
        self._in_dunder_hash_method = False
        self._reported_hash_lines: set[int] = set()
        self._seed64_vars: set[str] = set()
        self._seed64_param_dicts: dict[str, str] = {}
        self._imported_global_rng_names: dict[str, str] = {}
        self._imported_builtin_hash_names: set[str] = set()
        self._xgb_module_aliases: set[str] = {"xgboost", "xgb"}
        self._xgb_train_aliases: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name == "xgboost":
                self._xgb_module_aliases.add(alias.asname or alias.name)
            elif alias.name == "numpy.random":
                # Track alias for `import numpy.random as npr`
                local = alias.asname or alias.name
                self._imported_global_rng_names[f"{local}.*"] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        for alias in node.names:
            local = alias.asname or alias.name
            if mod == "numpy.random" and alias.name in _BANNED_GLOBAL_NP_RANDOM_METHODS:
                self._imported_global_rng_names[local] = f"numpy.random.{alias.name}"
            elif mod == "random" and alias.name in _BANNED_STDLIB_RANDOM_METHODS:
                self._imported_global_rng_names[local] = f"random.{alias.name}"
            elif mod == "builtins" and alias.name == "hash":
                self._imported_builtin_hash_names.add(local)
            elif mod == "xgboost" and alias.name in {"train", "cv"}:
                self._xgb_train_aliases.add(local)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        prev = self._in_dunder_hash_method
        prev_vars = set(self._seed64_vars)
        prev_dicts = dict(self._seed64_param_dicts)
        if node.name == "__hash__":
            self._in_dunder_hash_method = True
        self.generic_visit(node)
        self._in_dunder_hash_method = prev
        self._seed64_vars = prev_vars
        self._seed64_param_dicts = prev_dicts

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        prev = self._in_dunder_hash_method
        prev_vars = set(self._seed64_vars)
        prev_dicts = dict(self._seed64_param_dicts)
        self.generic_visit(node)
        self._in_dunder_hash_method = prev
        self._seed64_vars = prev_vars
        self._seed64_param_dicts = prev_dicts

    def _update_seed64_taint(self, target_name: str, value: ast.AST) -> None:
        dict_rule = _dict_expr_has_seed64_seed(value, self._seed64_vars, self._imported_builtin_hash_names)
        if dict_rule is not None:
            self._seed64_param_dicts[target_name] = dict_rule
            self._seed64_vars.discard(target_name)
            return
        if isinstance(value, ast.Name) and value.id in self._seed64_param_dicts:
            self._seed64_param_dicts[target_name] = self._seed64_param_dicts[value.id]
            self._seed64_vars.discard(target_name)
            return
        self._seed64_param_dicts.pop(target_name, None)

        if _expr_is_seed64_tainted(value, self._seed64_vars):
            self._seed64_vars.add(target_name)
        else:
            self._seed64_vars.discard(target_name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._update_seed64_taint(target.id, node.value)
            elif (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
                and target.slice.value in _SEED32_KWARGS
            ):
                if _expr_is_seed64_tainted(node.value, self._seed64_vars):
                    self._seed64_param_dicts[target.value.id] = "SEED64_PASSED_TO_SEED32_API"
                elif _contains_builtin_hash_call(node.value, self._imported_builtin_hash_names):
                    self._seed64_param_dicts[target.value.id] = "BANNED_BUILTIN_HASH_SEED"

        if _contains_builtin_hash_call(node.value, self._imported_builtin_hash_names):
            for target in node.targets:
                tname = target.id.lower() if isinstance(target, ast.Name) else ""
                if any(tok in tname for tok in ("seed", "rng", "random_state")):
                    self._reported_hash_lines.add(node.lineno)
                    self.violations.append(
                        DeterminismViolation(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            rule_id="BANNED_BUILTIN_HASH_SEED",
                            message="Builtin hash() is salted per process and forbidden for seeding; use derive_seed32/derive_seed64.",
                        )
                    )
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None and isinstance(node.target, ast.Name):
            self._update_seed64_taint(node.target.id, node.value)
        if node.value is not None and _contains_builtin_hash_call(node.value, self._imported_builtin_hash_names):
            tname = node.target.id.lower() if isinstance(node.target, ast.Name) else ""
            if any(tok in tname for tok in ("seed", "rng", "random_state")):
                self._reported_hash_lines.add(node.lineno)
                self.violations.append(
                    DeterminismViolation(
                        file_path=self.file_path,
                        line_no=node.lineno,
                        rule_id="BANNED_BUILTIN_HASH_SEED",
                        message="Builtin hash() is salted per process and forbidden for seeding; use derive_seed32/derive_seed64.",
                    )
                )
        self.generic_visit(node)

    def _is_xgboost_train_call(self, node: ast.Call, dname: str) -> bool:
        if isinstance(node.func, ast.Name) and node.func.id in self._xgb_train_aliases:
            return True
        parts = dname.split(".")
        if len(parts) == 2 and parts[0] in self._xgb_module_aliases and parts[1] in {"train", "cv"}:
            return True
        return False

    def visit_Call(self, node: ast.Call) -> None:
        cname = _call_name(node.func)
        dname = _dotted_name(node.func)

        # 1. Builtin hash() / builtins.hash() / aliased `from builtins import hash`
        if _is_builtin_hash_call(node, self._imported_builtin_hash_names):
            if not self._in_dunder_hash_method and self.ban_all_builtin_hash:
                if node.lineno not in self._reported_hash_lines:
                    self._reported_hash_lines.add(node.lineno)
                    self.violations.append(
                        DeterminismViolation(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            rule_id="BANNED_BUILTIN_HASH_SEED",
                            message="Python builtin hash() is process-salted and banned in crlm_v2; use SHA-256 via derive_seed32/derive_seed64.",
                        )
                    )

        # 2. Native xgboost.train(params, ...) / xgb.cv(params, ...) seed check
        if self._is_xgboost_train_call(node, dname):
            params_node: Optional[ast.AST] = None
            if node.args:
                params_node = node.args[0]
            else:
                for kw in node.keywords:
                    if kw.arg == "params":
                        params_node = kw.value
                        break
            if params_node is not None:
                rule = _dict_expr_has_seed64_seed(
                    params_node, self._seed64_vars, self._imported_builtin_hash_names
                )
                if rule is None and isinstance(params_node, ast.Name):
                    rule = self._seed64_param_dicts.get(params_node.id)
                if rule is not None:
                    self.violations.append(
                        DeterminismViolation(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            rule_id=rule,
                            message=(
                                f"Native {dname}(params=...) passes non-seed32/seed64 seed in params dict; "
                                f"MUST use derive_seed32() in [0, 2**32-1]."
                            ),
                        )
                    )

        for kw in node.keywords:
            if kw.arg and kw.arg.lower() in _SEED_CONTEXT_NAMES:
                if _contains_builtin_hash_call(kw.value, self._imported_builtin_hash_names):
                    self._reported_hash_lines.add(node.lineno)
                    self.violations.append(
                        DeterminismViolation(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            rule_id="BANNED_BUILTIN_HASH_SEED",
                            message=f"Builtin hash() passed to '{kw.arg}='; use derive_seed32/derive_seed64.",
                        )
                    )
                if cname in _SEED32_ONLY_CALLABLES and kw.arg in _SEED32_KWARGS:
                    if _expr_is_seed64_tainted(kw.value, self._seed64_vars):
                        self.violations.append(
                            DeterminismViolation(
                                file_path=self.file_path,
                                line_no=node.lineno,
                                rule_id="SEED64_PASSED_TO_SEED32_API",
                                message=(
                                    f"64-bit seed passed to {cname}({kw.arg}=...); "
                                    f"MUST use derive_seed32() in [0, 2**32-1]."
                                ),
                            )
                        )

        if cname in _RNG_CONSTRUCTOR_NAMES:
            for arg in node.args:
                if _contains_builtin_hash_call(arg, self._imported_builtin_hash_names):
                    self._reported_hash_lines.add(node.lineno)
                    self.violations.append(
                        DeterminismViolation(
                            file_path=self.file_path,
                            line_no=node.lineno,
                            rule_id="BANNED_BUILTIN_HASH_SEED",
                            message=f"Builtin hash() passed to RNG constructor {dname}(); use derive_seed64/derive_seed32.",
                        )
                    )

        # 3. Direct imported global RNG call (`from numpy.random import permutation; permutation(...)`)
        if isinstance(node.func, ast.Name) and node.func.id in self._imported_global_rng_names:
            origin = self._imported_global_rng_names[node.func.id]
            self.violations.append(
                DeterminismViolation(
                    file_path=self.file_path,
                    line_no=node.lineno,
                    rule_id="BANNED_GLOBAL_RNG",
                    message=f"Imported global RNG call '{node.func.id}()' ({origin}) is prohibited; use local make_numpy_rng().",
                )
            )

        # 4. Attribute global numpy.random.* and stdlib random.* stateful calls
        parts = dname.split(".")
        if (
            len(parts) == 3
            and parts[0] in {"np", "numpy"}
            and parts[1] == "random"
            and parts[2] in _BANNED_GLOBAL_NP_RANDOM_METHODS
        ) or (
            len(parts) == 2
            and f"{parts[0]}.*" in self._imported_global_rng_names
            and parts[1] in _BANNED_GLOBAL_NP_RANDOM_METHODS
        ) or (
            len(parts) == 2
            and parts[0] == "random"
            and parts[1] in _BANNED_STDLIB_RANDOM_METHODS
        ):
            self.violations.append(
                DeterminismViolation(
                    file_path=self.file_path,
                    line_no=node.lineno,
                    rule_id="BANNED_GLOBAL_RNG",
                    message=f"Global RNG call '{dname}()' is prohibited; use local make_numpy_rng() / derive_seed32().",
                )
            )

        self.generic_visit(node)


def scan_file_for_determinism_violations(
    path: Path,
    *,
    ban_all_builtin_hash: bool = True,
) -> List[DeterminismViolation]:
    """Parse a single Python file with AST and return all determinism rule violations."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    visitor = _DeterminismASTVisitor(
        file_path=str(path),
        ban_all_builtin_hash=ban_all_builtin_hash,
    )
    visitor.visit(tree)
    return visitor.violations


def scan_source_tree_for_determinism_violations(
    roots: Iterable[Path] | Path,
    *,
    ban_all_builtin_hash: bool = True,
) -> List[DeterminismViolation]:
    """Recursively scan Python files under `roots` for determinism violations."""
    root_list = [roots] if isinstance(roots, Path) else list(roots)
    violations: list[DeterminismViolation] = []
    for root in root_list:
        if root.is_file() and root.suffix == ".py":
            violations.extend(
                scan_file_for_determinism_violations(
                    root, ban_all_builtin_hash=ban_all_builtin_hash
                )
            )
            continue
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            violations.extend(
                scan_file_for_determinism_violations(
                    py_file, ban_all_builtin_hash=ban_all_builtin_hash
                )
            )
    return violations

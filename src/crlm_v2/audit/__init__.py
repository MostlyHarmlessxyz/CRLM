"""M0 expression-blind external metadata, identity traceability, and model-availability audits."""

from __future__ import annotations

from typing import Any

__all__ = [
    "compute_binomial_quartet_survival_table",
    "run_external_identity_audit",
    "run_pascient_availability_check",
]


def __getattr__(name: str) -> Any:
    if name in ("compute_binomial_quartet_survival_table", "run_external_identity_audit"):
        from crlm_v2.audit import m0_external_identity_audit as _mod

        return getattr(_mod, name)
    if name == "run_pascient_availability_check":
        from crlm_v2.audit import m0_pascient_check as _mod

        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

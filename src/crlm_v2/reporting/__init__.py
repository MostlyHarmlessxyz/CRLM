"""CRLM V2.7 M8 Reporting & Full-Repository Integrity Closure Package."""

from __future__ import annotations

from crlm_v2.reporting.build_tables_and_figures import (
    EXPECTED_M7_REL_DELIVERABLES,
    EXPECTED_M8_BUILDER_REL_DELIVERABLES,
    EXPECTED_M8_REL_DELIVERABLES,
    KV_BINDING_REGEX,
    M8ReportBuildResult,
    build_m8_tables_figures_and_report,
    extract_locator_value,
    format_bound_value,
    prepare_external_overview_panel_series,
)
from crlm_v2.reporting.verify_v2_integrity import (
    FullIntegrityClosureReport,
    ReportBindingVerificationResult,
    run_full_v2_integrity_closure,
    verify_m7_m8_16test_report_dict,
    verify_report_key_value_bindings,
)

__all__ = [
    "EXPECTED_M7_REL_DELIVERABLES",
    "EXPECTED_M8_BUILDER_REL_DELIVERABLES",
    "EXPECTED_M8_REL_DELIVERABLES",
    "FullIntegrityClosureReport",
    "KV_BINDING_REGEX",
    "M8ReportBuildResult",
    "ReportBindingVerificationResult",
    "build_m8_tables_figures_and_report",
    "extract_locator_value",
    "format_bound_value",
    "prepare_external_overview_panel_series",
    "run_full_v2_integrity_closure",
    "verify_m7_m8_16test_report_dict",
    "verify_report_key_value_bindings",
]

"""Unified frozen-model patient inference CLI (`crlm-v2 predict`)."""

from crlm_v2.cli.predict_cli import (
    load_predictor_bundle,
    main,
    run_frozen_prediction,
    save_predictor_bundle,
)

__all__ = [
    "load_predictor_bundle",
    "main",
    "run_frozen_prediction",
    "save_predictor_bundle",
]

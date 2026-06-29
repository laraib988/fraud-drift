"""
evaluation - Comprehensive metrics and statistical validation.

This package provides fraud-detection-specific evaluation metrics
(PR-AUC, cost-sensitive scoring, FPR-constrained thresholds) and
rigorous statistical validation (Friedman test, Nemenyi post-hoc,
bootstrapped confidence intervals).
"""

from .metrics import (
    compute_all_metrics,
    compute_fpr_at_threshold,
    compute_temporal_stability,
    measure_inference_time,
)
from .statistical import (
    friedman_test,
    nemenyi_posthoc,
    bootstrap_confidence_interval,
    format_results_table,
)

__all__ = [
    "compute_all_metrics",
    "compute_fpr_at_threshold",
    "compute_temporal_stability",
    "measure_inference_time",
    "friedman_test",
    "nemenyi_posthoc",
    "bootstrap_confidence_interval",
    "format_results_table",
]

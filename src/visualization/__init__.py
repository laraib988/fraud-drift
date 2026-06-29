"""
visualization - Publication-quality plotting for fraud detection analysis.

This package provides matplotlib/seaborn-based plotting utilities
for generating publication-ready figures including PR curves,
confusion matrices, drift performance timelines, model comparisons,
cost-benefit tradeoff curves, and threshold analysis plots.
"""

from .plots import (
    set_publication_style,
    plot_pr_curves,
    plot_confusion_matrix,
    plot_drift_performance,
    plot_weight_evolution,
    plot_model_comparison_bar,
    plot_cost_tradeoff,
    plot_threshold_analysis,
)

__all__ = [
    "set_publication_style",
    "plot_pr_curves",
    "plot_confusion_matrix",
    "plot_drift_performance",
    "plot_weight_evolution",
    "plot_model_comparison_bar",
    "plot_cost_tradeoff",
    "plot_threshold_analysis",
]

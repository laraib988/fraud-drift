"""
drift - Concept drift detection and temporal analysis.

This package provides tools for detecting and handling concept drift
in financial fraud detection systems, including temporal walk-forward
splitting, ADWIN-based drift monitoring, and synthetic drift injection.
"""

from .detector import TemporalWindowSplitter, DriftMonitor, inject_drift

__all__ = ["TemporalWindowSplitter", "DriftMonitor", "inject_drift"]

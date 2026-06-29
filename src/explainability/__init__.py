"""
explainability - SHAP-based model explainability analysis.

This package provides tools for interpreting fraud detection model
predictions using SHAP values, including global/local explanations,
feature stability analysis across temporal windows, and automated
report generation.
"""

from .shap_analysis import SHAPExplainer

__all__ = ["SHAPExplainer"]

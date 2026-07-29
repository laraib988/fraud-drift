"""
Models package for the Hybrid Fraud Detection Framework.
========================================================

Exports
-------
- ``get_model``                    – factory for individual supervised classifiers
- ``SupervisedEnsemble``           – soft-voting ensemble of RF / XGBoost / LightGBM
- ``AnomalyDetector``              – Isolation-Forest wrapper with normalised scoring
- ``HybridFraudFusionClassifier``  – ADWIN-driven adaptive fusion layer (HFFL)
"""

from .supervised import get_model, SupervisedEnsemble, safe_predict_proba
from .anomaly import AnomalyDetector
from .fusion import HybridFraudFusionClassifier

__all__ = [
    "get_model",
    "SupervisedEnsemble",
    "safe_predict_proba",
    "AnomalyDetector",
    "HybridFraudFusionClassifier",
]

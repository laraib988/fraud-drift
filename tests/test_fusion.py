"""
Unit Tests: HFFL Fusion Layer
==============================
Validates weight adjustment, score normalization, threshold optimization,
and drift mode switching.
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data.download import generate_synthetic_data
from src.data.balance import apply_smote
from src.models.supervised import SupervisedEnsemble, get_model
from src.models.anomaly import AnomalyDetector
from src.models.fusion import HybridFraudFusionClassifier


# ── Fixtures ──

@pytest.fixture(scope="module")
def trained_hffl():
    """Train an HFFL model on small synthetic data (shared across tests)."""
    X, y, _ = generate_synthetic_data(
        n_samples=3000, n_features=15, fraud_rate=0.05,
        n_temporal_windows=3, random_state=42,
    )
    # Remove non-numeric and temporal columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    temporal_cols = [c for c in numeric_cols if 'TransactionDT' in c or 'temporal' in c.lower()]
    feature_cols = [c for c in numeric_cols if c not in temporal_cols]
    X_feat = X[feature_cols].copy()

    # Simple train/test split (first 80% train, last 20% test)
    split_idx = int(len(X_feat) * 0.8)
    X_train, X_test = X_feat.iloc[:split_idx], X_feat.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Apply SMOTE
    X_train_bal, y_train_bal = apply_smote(X_train, y_train)

    # Train components
    ensemble = SupervisedEnsemble(model_names=["RandomForest", "XGBoost"])
    ensemble.fit(X_train_bal, y_train_bal)

    anomaly = AnomalyDetector()
    anomaly.fit(X_train)

    # Build HFFL
    hffl = HybridFraudFusionClassifier(
        supervised_model=ensemble,
        anomaly_model=anomaly,
        w_supervised=0.8,
        w_anomaly=0.2,
    )
    hffl.is_fitted = True

    return hffl, X_test, y_test


# ── Test: Weight Management ──

class TestWeights:
    def test_initial_weights(self, trained_hffl):
        hffl, _, _ = trained_hffl
        assert hffl.w_supervised == 0.8
        assert hffl.w_anomaly == 0.2

    def test_drift_mode_switches_weights(self, trained_hffl):
        hffl, _, _ = trained_hffl
        hffl.set_drift_mode(True)
        assert hffl.w_supervised == config.HFFL["drift_weights"][0]
        assert hffl.w_anomaly == config.HFFL["drift_weights"][1]

        # Reset
        hffl.set_drift_mode(False)
        assert hffl.w_supervised == config.HFFL["stable_weights"][0]
        assert hffl.w_anomaly == config.HFFL["stable_weights"][1]

    def test_weights_sum_to_one(self, trained_hffl):
        hffl, _, _ = trained_hffl
        assert abs(hffl.w_supervised + hffl.w_anomaly - 1.0) < 1e-10

        hffl.set_drift_mode(True)
        assert abs(hffl.w_supervised + hffl.w_anomaly - 1.0) < 1e-10
        hffl.set_drift_mode(False)


# ── Test: Prediction ──

class TestPrediction:
    def test_predict_proba_shape(self, trained_hffl):
        hffl, X_test, _ = trained_hffl
        proba = hffl.predict_proba(X_test)
        assert proba.shape == (len(X_test), 2), f"Expected shape ({len(X_test)}, 2), got {proba.shape}"

    def test_predict_proba_range(self, trained_hffl):
        hffl, X_test, _ = trained_hffl
        proba = hffl.predict_proba(X_test)
        assert proba.min() >= 0.0, f"Probabilities below 0: min={proba.min()}"
        assert proba.max() <= 1.0, f"Probabilities above 1: max={proba.max()}"

    def test_predict_proba_sums_to_one(self, trained_hffl):
        hffl, X_test, _ = trained_hffl
        proba = hffl.predict_proba(X_test)
        row_sums = proba.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6), f"Row sums don't equal 1: {row_sums[:5]}"

    def test_predict_returns_binary(self, trained_hffl):
        hffl, X_test, _ = trained_hffl
        preds = hffl.predict(X_test)
        unique = set(np.unique(preds))
        assert unique.issubset({0, 1}), f"Expected binary predictions, got {unique}"

    def test_drift_mode_changes_scores(self, trained_hffl):
        """When weights shift, predictions should change."""
        hffl, X_test, _ = trained_hffl
        hffl.set_drift_mode(False)
        proba_stable = hffl.predict_proba(X_test)[:, 1].copy()

        hffl.set_drift_mode(True)
        proba_drift = hffl.predict_proba(X_test)[:, 1].copy()

        # Scores should differ (different weights)
        assert not np.allclose(proba_stable, proba_drift, atol=1e-6), \
            "Drift mode did not change predictions"

        # Reset
        hffl.set_drift_mode(False)


# ── Test: Threshold Optimization ──

class TestThresholdOptimization:
    def test_optimize_threshold_returns_valid(self, trained_hffl):
        hffl, X_test, y_test = trained_hffl
        threshold = hffl.optimize_threshold(X_test, y_test, target_fpr=0.01)
        assert 0.0 <= threshold <= 1.0, f"Invalid threshold: {threshold}"

    def test_higher_fpr_gives_lower_threshold(self, trained_hffl):
        """A higher allowed FPR should yield a lower (more permissive) threshold."""
        hffl, X_test, y_test = trained_hffl
        thr_strict = hffl.optimize_threshold(X_test, y_test, target_fpr=0.001)
        thr_relaxed = hffl.optimize_threshold(X_test, y_test, target_fpr=0.05)
        # Generally, stricter FPR → higher threshold
        assert thr_strict >= thr_relaxed - 0.05, \
            f"Strict threshold ({thr_strict}) should be >= relaxed ({thr_relaxed})"


# ── Test: Score Fusion Mathematics ──

class TestFusionMath:
    def test_fusion_is_weighted_sum(self, trained_hffl):
        """Verify F(x) = w1*P_ensemble(x) + w2*S_anomaly(x)."""
        hffl, X_test, _ = trained_hffl
        X_small = X_test.iloc[:10] if hasattr(X_test, 'iloc') else X_test[:10]

        # Get individual scores
        p_sup = hffl.supervised_model.predict_proba(X_small)[:, 1]
        s_anom = hffl.anomaly_model.get_normalized_scores(X_small)

        # Manually compute fusion
        expected = hffl.w_supervised * p_sup + hffl.w_anomaly * s_anom
        expected = np.clip(expected, 0, 1)

        # Get HFFL output
        actual = hffl.predict_proba(X_small)[:, 1]

        np.testing.assert_allclose(actual, expected, atol=1e-4,
            err_msg="HFFL fusion does not match expected weighted sum")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

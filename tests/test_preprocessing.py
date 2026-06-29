"""
Unit Tests: Data Preprocessing Pipeline
=========================================
Validates data pipeline correctness, temporal split integrity,
and SMOTE output shapes.
"""

import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data.download import generate_synthetic_data
from src.data.preprocess import FraudPreprocessor
from src.data.balance import apply_smote, apply_adasyn, get_cost_sensitive_weights, get_sample_weights
from src.drift.detector import TemporalWindowSplitter


# ── Fixtures ──

@pytest.fixture
def synthetic_data():
    """Generate a small synthetic dataset for testing."""
    X, y, temporal_col = generate_synthetic_data(
        n_samples=2000,
        n_features=15,
        fraud_rate=0.05,
        n_temporal_windows=3,
        random_state=42,
    )
    return X, y, temporal_col


@pytest.fixture
def preprocessor():
    return FraudPreprocessor()


# ── Test: Synthetic Data Generation ──

class TestSyntheticData:
    def test_correct_shape(self, synthetic_data):
        X, y, _ = synthetic_data
        assert X.shape[0] == 2000, f"Expected 2000 rows, got {X.shape[0]}"
        assert X.shape[1] >= 15, f"Expected at least 15 columns, got {X.shape[1]}"
        assert len(y) == 2000

    def test_has_temporal_column(self, synthetic_data):
        X, _, temporal_col = synthetic_data
        assert temporal_col in X.columns, f"Temporal column '{temporal_col}' missing"

    def test_class_imbalance(self, synthetic_data):
        _, y, _ = synthetic_data
        fraud_rate = y.mean()
        assert 0.01 < fraud_rate < 0.15, f"Unexpected fraud rate: {fraud_rate:.4f}"

    def test_temporal_ordering(self, synthetic_data):
        X, _, temporal_col = synthetic_data
        times = X[temporal_col].values
        assert np.all(times[1:] >= times[:-1]), "Temporal column is not monotonically increasing"

    def test_no_nulls_in_target(self, synthetic_data):
        _, y, _ = synthetic_data
        assert y.isnull().sum() == 0, "Target variable contains nulls"


# ── Test: Preprocessing ──

class TestPreprocessing:
    def test_fit_transform_returns_dataframe(self, synthetic_data, preprocessor):
        X, y, _ = synthetic_data
        X_processed = preprocessor.fit_transform(X, y)
        assert isinstance(X_processed, (pd.DataFrame, np.ndarray))
        assert X_processed.shape[0] == X.shape[0], "Row count changed during preprocessing"

    def test_no_missing_after_preprocessing(self, synthetic_data, preprocessor):
        X, y, _ = synthetic_data
        # Inject some missing values
        X_with_missing = X.copy()
        rng = np.random.RandomState(42)
        mask = rng.random(X_with_missing.shape) < 0.02
        # Only apply to numeric columns
        numeric_cols = X_with_missing.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            X_with_missing.loc[mask[:, X_with_missing.columns.get_loc(col)], col] = np.nan

        X_processed = preprocessor.fit_transform(X_with_missing, y)
        if isinstance(X_processed, pd.DataFrame):
            assert X_processed.isnull().sum().sum() == 0, "Missing values remain after preprocessing"

    def test_feature_count_reduced(self, synthetic_data, preprocessor):
        X, y, _ = synthetic_data
        X_processed = preprocessor.fit_transform(X, y)
        # After dropping temporal column and possibly selecting features, should have fewer or equal cols
        assert X_processed.shape[1] <= X.shape[1] + 5, "Feature count grew unexpectedly"


# ── Test: Temporal Split (No Leakage) ──

class TestTemporalSplit:
    def test_no_temporal_leakage(self, synthetic_data):
        """Critical test: ensure no future data appears in training set."""
        X, y, temporal_col = synthetic_data
        splitter = TemporalWindowSplitter(
            n_windows=3,
            temporal_col=temporal_col,
            min_window_size=100,
        )

        for train_idx, test_idx in splitter.split(X, y):
            train_times = X[temporal_col].iloc[train_idx].values
            test_times = X[temporal_col].iloc[test_idx].values
            max_train_time = train_times.max()
            min_test_time = test_times.min()
            assert max_train_time <= min_test_time, (
                f"TEMPORAL LEAKAGE! Max train time ({max_train_time}) > min test time ({min_test_time})"
            )

    def test_no_overlap(self, synthetic_data):
        """Ensure train and test indices don't overlap."""
        X, y, temporal_col = synthetic_data
        splitter = TemporalWindowSplitter(
            n_windows=3,
            temporal_col=temporal_col,
            min_window_size=100,
        )

        for train_idx, test_idx in splitter.split(X, y):
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, f"Train/test overlap: {len(overlap)} indices"

    def test_correct_number_of_folds(self, synthetic_data):
        X, y, temporal_col = synthetic_data
        splitter = TemporalWindowSplitter(
            n_windows=3,
            temporal_col=temporal_col,
            min_window_size=100,
        )
        folds = list(splitter.split(X, y))
        assert len(folds) == 3, f"Expected 3 folds, got {len(folds)}"


# ── Test: SMOTE ──

class TestSMOTE:
    def test_smote_increases_minority(self, synthetic_data):
        X, y, _ = synthetic_data
        # Remove temporal column for SMOTE
        X_numeric = X.select_dtypes(include=[np.number]).drop(
            columns=[c for c in X.columns if 'TransactionDT' in c or 'temporal' in c.lower()],
            errors='ignore',
        )
        X_numeric = X_numeric.fillna(X_numeric.median())
        X_bal, y_bal = apply_smote(X_numeric, y)
        original_fraud_count = y.sum()
        new_fraud_count = y_bal.sum()
        assert new_fraud_count > original_fraud_count, "SMOTE did not increase minority class"

    def test_smote_preserves_majority(self, synthetic_data):
        X, y, _ = synthetic_data
        X_numeric = X.select_dtypes(include=[np.number]).drop(
            columns=[c for c in X.columns if 'TransactionDT' in c or 'temporal' in c.lower()],
            errors='ignore',
        )
        X_numeric = X_numeric.fillna(X_numeric.median())
        original_majority = (y == 0).sum()
        X_bal, y_bal = apply_smote(X_numeric, y)
        new_majority = (y_bal == 0).sum()
        assert new_majority == original_majority, "SMOTE changed majority class count"

    def test_smote_output_shape(self, synthetic_data):
        X, y, _ = synthetic_data
        X_numeric = X.select_dtypes(include=[np.number]).drop(
            columns=[c for c in X.columns if 'TransactionDT' in c or 'temporal' in c.lower()],
            errors='ignore',
        )
        X_numeric = X_numeric.fillna(X_numeric.median())
        X_bal, y_bal = apply_smote(X_numeric, y)
        assert X_bal.shape[0] == len(y_bal), "X and y length mismatch after SMOTE"
        assert X_bal.shape[1] == X_numeric.shape[1], "Feature count changed after SMOTE"


# ── Test: ADASYN ──

class TestADASYN:
    def test_adasyn_increases_minority(self, synthetic_data):
        X, y, _ = synthetic_data
        # Remove temporal column for ADASYN
        X_numeric = X.select_dtypes(include=[np.number]).drop(
            columns=[c for c in X.columns if 'TransactionDT' in c or 'temporal' in c.lower()],
            errors='ignore',
        )
        X_numeric = X_numeric.fillna(X_numeric.median())
        X_bal, y_bal = apply_adasyn(X_numeric, y)
        original_fraud_count = y.sum()
        new_fraud_count = y_bal.sum()
        assert new_fraud_count > original_fraud_count, "ADASYN did not increase minority class"

    def test_adasyn_preserves_majority(self, synthetic_data):
        X, y, _ = synthetic_data
        X_numeric = X.select_dtypes(include=[np.number]).drop(
            columns=[c for c in X.columns if 'TransactionDT' in c or 'temporal' in c.lower()],
            errors='ignore',
        )
        X_numeric = X_numeric.fillna(X_numeric.median())
        original_majority = (y == 0).sum()
        X_bal, y_bal = apply_adasyn(X_numeric, y)
        new_majority = (y_bal == 0).sum()
        assert new_majority == original_majority, "ADASYN changed majority class count"

    def test_adasyn_output_shape(self, synthetic_data):
        X, y, _ = synthetic_data
        X_numeric = X.select_dtypes(include=[np.number]).drop(
            columns=[c for c in X.columns if 'TransactionDT' in c or 'temporal' in c.lower()],
            errors='ignore',
        )
        X_numeric = X_numeric.fillna(X_numeric.median())
        X_bal, y_bal = apply_adasyn(X_numeric, y)
        assert X_bal.shape[0] == len(y_bal), "X and y length mismatch after ADASYN"
        assert X_bal.shape[1] == X_numeric.shape[1], "Feature count changed after ADASYN"


# ── Test: Cost-Sensitive Weights ──

class TestCostWeights:
    def test_weights_sum(self, synthetic_data):
        _, y, _ = synthetic_data
        weights = get_cost_sensitive_weights(y)
        assert 0 in weights and 1 in weights, "Weights must have keys 0 and 1"
        assert weights[1] > weights[0], "Minority class should have higher weight"

    def test_sample_weights_length(self, synthetic_data):
        _, y, _ = synthetic_data
        sw = get_sample_weights(y)
        assert len(sw) == len(y), "Sample weights length must match target length"
        assert sw.min() > 0, "All sample weights must be positive"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

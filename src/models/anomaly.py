"""
anomaly.py – Isolation Forest Anomaly Detector
===============================================

A thin, scikit-learn-compatible wrapper around
:class:`~sklearn.ensemble.IsolationForest` that adds
min-max normalised anomaly scores in [0, 1].

Design note
-----------
``IsolationForest.score_samples`` returns *negative* anomaly scores
(lower ⇒ more anomalous).  ``get_normalized_scores`` flips the sign
before scaling so that **higher values mean more anomalous** – which
aligns with the fusion layer's expectation of a fraud probability.
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

# ── project config import ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)


class AnomalyDetector(BaseEstimator):
    """Isolation-Forest wrapper with normalised anomaly scoring.

    Parameters
    ----------
    params : dict, optional
        Override defaults in ``config.MODEL_PARAMS['IsolationForest']``.

    Attributes
    ----------
    model_ : IsolationForest
        The fitted Isolation Forest estimator.
    scaler_ : MinMaxScaler
        Scaler fitted on the *training* anomaly scores so that all
        future scores are projected to [0, 1] consistently.

    Examples
    --------
    >>> det = AnomalyDetector()
    >>> det.fit(X_train)
    >>> scores = det.get_normalized_scores(X_test)
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        base_params: Dict[str, Any] = copy.deepcopy(
            config.MODEL_PARAMS.get("IsolationForest", {})
        )
        if params:
            base_params.update(params)

        self.params = base_params
        self.model_: Optional[IsolationForest] = None
        self.scaler_: Optional[MinMaxScaler] = None
        self._is_fitted: bool = False

    # ── fit ──────────────────────────────────────────────────────────
    def fit(self, X: Union[np.ndarray, pd.DataFrame]) -> "AnomalyDetector":
        """Train the Isolation Forest and fit the score normaliser.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data (*not* labels – unsupervised).

        Returns
        -------
        self
        """
        X_arr = np.asarray(X)
        logger.info(
            "Fitting IsolationForest on %d samples, %d features …",
            X_arr.shape[0],
            X_arr.shape[1],
        )

        self.model_ = IsolationForest(**self.params)
        self.model_.fit(X_arr)

        # Fit scaler on training-set anomaly scores so we can reuse
        # the same mapping at prediction time.
        raw_scores = self._raw_anomaly_scores(X_arr)
        self.scaler_ = MinMaxScaler(feature_range=(0, 1))
        self.scaler_.fit(raw_scores.reshape(-1, 1))

        self.n_features_in_ = X_arr.shape[1]
        self._is_fitted = True
        logger.info("IsolationForest fitted successfully.")
        return self

    # ── score_samples ────────────────────────────────────────────────
    def score_samples(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Return raw anomaly scores from the Isolation Forest.

        These are the *negative* of the anomaly score – lower values
        indicate more anomalous observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        scores : ndarray of shape (n_samples,)
        """
        self._check_is_fitted()
        return self.model_.score_samples(np.asarray(X))

    # ── get_normalized_scores ────────────────────────────────────────
    def get_normalized_scores(
        self, X: Union[np.ndarray, pd.DataFrame]
    ) -> np.ndarray:
        """Normalised anomaly scores in [0, 1].

        **Higher values ⇒ more anomalous** (potential fraud).

        The normalisation uses the :class:`MinMaxScaler` fitted on the
        training data, so relative rankings are preserved and scores are
        comparable across batches.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        scores : ndarray of shape (n_samples,)
        """
        self._check_is_fitted()
        raw = self._raw_anomaly_scores(np.asarray(X))
        normalised = self.scaler_.transform(raw.reshape(-1, 1)).ravel()
        # Clip in case unseen data falls outside training range
        return np.clip(normalised, 0.0, 1.0)

    # ── internal helpers ─────────────────────────────────────────────
    def _raw_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Negate sklearn scores so that *higher* = more anomalous."""
        return -self.model_.score_samples(X)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "AnomalyDetector is not fitted yet. Call fit() first."
            )

    def __repr__(self) -> str:
        return (
            f"AnomalyDetector(contamination="
            f"{self.params.get('contamination', '?')}, "
            f"fitted={self._is_fitted})"
        )

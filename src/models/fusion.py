"""
fusion.py – Hybrid Fraud Fusion Layer (HFFL)
=============================================

**This is the core novel contribution of the project.**

The :class:`HybridFraudFusionClassifier` combines a supervised
ensemble layer with an unsupervised anomaly-detection layer via
a convex combination whose weights adapt in real time:

.. math::

    F(x) = w_1(t) \\cdot P_{\\text{ensemble}}(x)
          + w_2(t) \\cdot S_{\\text{anomaly}}(x)

Weight regimes
--------------
* **Stable**:  ``w_1 = 0.80,  w_2 = 0.20``  — supervised is trusted.
* **Drift**:   ``w_1 = 0.40,  w_2 = 0.60``  — anomaly signal up-weighted
  because the supervised models may be stale.

Drift detection
---------------
`river.drift.ADWIN <https://riverml.xyz/latest/api/drift/ADWIN/>`_ monitors
the *rolling false-positive indicator* of the ensemble's predictions in
each temporal window.  When ADWIN flags a distributional shift the
classifier switches to drift-mode weights.

Scikit-learn compatibility
--------------------------
The class inherits from :class:`~sklearn.base.BaseEstimator` and
:class:`~sklearn.base.ClassifierMixin`, so it can be used inside
pipelines, cross-validation, and other sklearn utilities.
"""

from __future__ import annotations

import copy
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from river.drift import ADWIN
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import MinMaxScaler

# ── project config import ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)


# ======================================================================
# Small data-classes for structured logging
# ======================================================================
@dataclass
class DriftEvent:
    """Record of a single ADWIN drift-detection event."""

    window_index: int
    sample_index: int
    fpr_at_detection: float
    weight_before: Tuple[float, float]
    weight_after: Tuple[float, float]


@dataclass
class WindowMetrics:
    """Metrics computed within a single temporal evaluation window."""

    window_index: int
    n_samples: int
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    fpr_at_threshold: Optional[float] = None
    drift_detected: bool = False
    weights_used: Tuple[float, float] = (0.80, 0.20)


# ======================================================================
# HybridFraudFusionClassifier
# ======================================================================
class HybridFraudFusionClassifier(BaseEstimator, ClassifierMixin):
    """ADWIN-driven adaptive fusion of supervised + anomaly layers.

    Parameters
    ----------
    supervised_model : BaseEstimator
        A fitted (or unfitted) supervised classifier exposing
        ``fit``, ``predict``, and ``predict_proba``.
        Typically a :class:`~supervised.SupervisedEnsemble`.
    anomaly_model : BaseEstimator
        A fitted (or unfitted) anomaly detector exposing ``fit``
        and ``get_normalized_scores``.
        Typically an :class:`~anomaly.AnomalyDetector`.
    w_supervised : float, default 0.80
        Initial weight for the supervised probability.
    w_anomaly : float, default 0.20
        Initial weight for the anomaly score.
    adwin_delta : float, default 0.002
        Sensitivity of the ADWIN change detector.

    Attributes
    ----------
    classes_ : ndarray
        ``[0, 1]``
    drift_log_ : list of DriftEvent
        Every drift event logged during ``evaluate_with_drift``.
    _is_drift_mode : bool
        Whether the model is currently in drift-adapted weight mode.
    """

    # ─── constructor ─────────────────────────────────────────────────
    def __init__(
        self,
        supervised_model: BaseEstimator,
        anomaly_model: BaseEstimator,
        w_supervised: float = 0.80,
        w_anomaly: float = 0.20,
        adwin_delta: float = 0.002,
    ) -> None:
        self.supervised_model = supervised_model
        self.anomaly_model = anomaly_model
        self.w_supervised = w_supervised
        self.w_anomaly = w_anomaly
        self.adwin_delta = adwin_delta

        # internal state
        self._is_drift_mode: bool = False
        self.drift_log_: List[DriftEvent] = []
        self.classes_ = np.array([0, 1])
        self._anomaly_scaler: Optional[MinMaxScaler] = None
        self._is_fitted: bool = False
        self._threshold: float = 0.5

    # ─── properties ──────────────────────────────────────────────────
    @property
    def weights(self) -> Tuple[float, float]:
        """Current (w_supervised, w_anomaly) weight pair."""
        return (self.w_supervised, self.w_anomaly)

    @property
    def is_drift_mode(self) -> bool:
        """Whether drift-adapted weights are active."""
        return self._is_drift_mode

    @property
    def drift_log(self) -> List[DriftEvent]:
        """Full log of drift events detected during evaluation."""
        return self.drift_log_

    @property
    def is_fitted(self) -> bool:
        """Whether the classifier is fitted."""
        return self._is_fitted

    @is_fitted.setter
    def is_fitted(self, value: bool) -> None:
        self._is_fitted = value

    # ─── fit ─────────────────────────────────────────────────────────
    def fit(
        self,
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> "HybridFraudFusionClassifier":
        """Train both layers and fit the anomaly-score normaliser.

        Parameters
        ----------
        X_train : array-like (n_samples, n_features)
        y_train : array-like (n_samples,)
        sample_weight : array-like (n_samples,), optional

        Returns
        -------
        self
        """
        X_arr = np.asarray(X_train)
        y_arr = np.asarray(y_train).ravel()

        logger.info("Fitting supervised layer …")
        fit_kw: Dict[str, Any] = {}
        if sample_weight is not None:
            fit_kw["sample_weight"] = sample_weight
        self.supervised_model.fit(X_arr, y_arr, **fit_kw)

        logger.info("Fitting anomaly layer …")
        self.anomaly_model.fit(X_arr)

        # Fit a dedicated MinMaxScaler on the anomaly scores produced
        # from the *training* data.  This is stored separately from any
        # scaler that AnomalyDetector may have internally so the fusion
        # layer is self-contained.
        raw_anomaly = self._get_anomaly_scores_raw(X_arr)
        self._anomaly_scaler = MinMaxScaler(feature_range=(0, 1))
        self._anomaly_scaler.fit(raw_anomaly.reshape(-1, 1))

        self.n_features_in_ = X_arr.shape[1]
        self._is_fitted = True
        logger.info(
            "HybridFraudFusionClassifier fitted.  "
            "Weights: supervised=%.2f, anomaly=%.2f",
            self.w_supervised,
            self.w_anomaly,
        )
        return self

    # ─── weight management ───────────────────────────────────────────
    def set_weights(self, w_supervised: float, w_anomaly: float) -> None:
        """Manually set fusion weights.

        Parameters
        ----------
        w_supervised, w_anomaly : float
            Must sum to 1.0.

        Raises
        ------
        ValueError
            If weights do not sum to 1.0 (within tolerance).
        """
        if not np.isclose(w_supervised + w_anomaly, 1.0, atol=1e-6):
            raise ValueError(
                f"Weights must sum to 1.0, got "
                f"{w_supervised} + {w_anomaly} = {w_supervised + w_anomaly}"
            )
        self.w_supervised = w_supervised
        self.w_anomaly = w_anomaly
        logger.info(
            "Weights updated → supervised=%.3f, anomaly=%.3f",
            w_supervised,
            w_anomaly,
        )

    def set_drift_mode(self, drift_detected: bool) -> None:
        """Switch between stable and drift weight configurations.

        Uses the weight pairs defined in ``config.HFFL``.

        Parameters
        ----------
        drift_detected : bool
        """
        self._is_drift_mode = drift_detected
        if drift_detected:
            w_sup, w_ano = config.HFFL["drift_weights"]
            logger.warning(
                "DRIFT MODE ACTIVATED → weights: supervised=%.2f, anomaly=%.2f",
                w_sup,
                w_ano,
            )
        else:
            w_sup, w_ano = config.HFFL["stable_weights"]
            logger.info(
                "Stable mode restored → weights: supervised=%.2f, anomaly=%.2f",
                w_sup,
                w_ano,
            )
        self.w_supervised = w_sup
        self.w_anomaly = w_ano

    # ─── predict_proba ───────────────────────────────────────────────
    def predict_proba(
        self, X: Union[np.ndarray, pd.DataFrame]
    ) -> np.ndarray:
        """Compute fused fraud probability.

        .. math::

            F(x) = w_1 \\cdot P_{\\text{ensemble}}(x)
                  + w_2 \\cdot S_{\\text{anomaly}}(x)

        Parameters
        ----------
        X : array-like (n_samples, n_features)

        Returns
        -------
        probas : ndarray of shape (n_samples, 2)
            ``[:, 0]`` = P(legitimate), ``[:, 1]`` = P(fraud).
        """
        self._check_is_fitted()
        X_arr = np.asarray(X)

        p_supervised = self.supervised_model.predict_proba(X_arr)[:, 1]
        s_anomaly = self._get_normalized_anomaly_scores(X_arr)

        fraud_score = (
            self.w_supervised * p_supervised + self.w_anomaly * s_anomaly
        )
        fraud_score = np.clip(fraud_score, 0.0, 1.0)

        probas = np.column_stack([1.0 - fraud_score, fraud_score])
        return probas

    # ─── predict ─────────────────────────────────────────────────────
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Binary classification.

        Parameters
        ----------
        X : array-like (n_samples, n_features)
        threshold : float, optional
            Decision threshold on P(fraud).  Defaults to the value set
            by :meth:`optimize_threshold` or 0.5.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
        """
        t = threshold if threshold is not None else self._threshold
        fraud_prob = self.predict_proba(X)[:, 1]
        return (fraud_prob >= t).astype(np.int32)

    # ─── threshold optimisation ──────────────────────────────────────
    def optimize_threshold(
        self,
        X_val: Union[np.ndarray, pd.DataFrame],
        y_val: Union[np.ndarray, pd.Series],
        target_fpr: float = 0.01,
    ) -> float:
        """Find the decision threshold that achieves a target FPR.

        Parameters
        ----------
        X_val : array-like (n_samples, n_features)
        y_val : array-like (n_samples,)
        target_fpr : float, default 0.01

        Returns
        -------
        threshold : float
            Optimal threshold; also stored in ``self._threshold``.
        """
        y_val_arr = np.asarray(y_val).ravel()
        fraud_prob = self.predict_proba(X_val)[:, 1]

        fpr, tpr, thresholds = roc_curve(y_val_arr, fraud_prob)

        # Find the largest threshold whose FPR ≤ target_fpr
        valid = fpr <= target_fpr
        if not np.any(valid):
            logger.warning(
                "Cannot achieve target FPR=%.4f; using closest available.", target_fpr
            )
            idx = np.argmin(np.abs(fpr - target_fpr))
        else:
            # Among valid thresholds pick the one with highest TPR
            idx = np.where(valid)[0][np.argmax(tpr[valid])]

        self._threshold = float(thresholds[idx])
        achieved_fpr = float(fpr[idx])
        achieved_tpr = float(tpr[idx])
        logger.info(
            "Threshold optimised: %.4f  →  FPR=%.4f, TPR=%.4f  "
            "(target FPR=%.4f)",
            self._threshold,
            achieved_fpr,
            achieved_tpr,
            target_fpr,
        )
        return self._threshold

    # ─── weight optimisation ─────────────────────────────────────────
    def optimize_weights(
        self,
        X_val: Union[np.ndarray, pd.DataFrame],
        y_val: Union[np.ndarray, pd.Series],
        metric: str = "pr_auc",
    ) -> Tuple[float, float]:
        """Grid-search the best weight combination on validation data.

        Parameters
        ----------
        X_val : array-like (n_samples, n_features)
        y_val : array-like (n_samples,)
        metric : str, default ``'pr_auc'``
            Objective to maximise.  One of ``'pr_auc'``, ``'roc_auc'``.

        Returns
        -------
        best_weights : tuple of (w_supervised, w_anomaly)
            Also applied to the model via ``set_weights``.
        """
        self._check_is_fitted()
        X_arr = np.asarray(X_val)
        y_arr = np.asarray(y_val).ravel()

        grid = config.HFFL["weight_optimization_grid"]["w_supervised"]
        p_sup = self.supervised_model.predict_proba(X_arr)[:, 1]
        s_ano = self._get_normalized_anomaly_scores(X_arr)

        best_score = -np.inf
        best_w_sup = self.w_supervised

        scorer = {
            "pr_auc": average_precision_score,
            "roc_auc": roc_auc_score,
        }
        if metric not in scorer:
            raise ValueError(f"Unknown metric '{metric}'. Choose from {list(scorer)}.")

        score_fn = scorer[metric]

        for w_sup in grid:
            w_ano = 1.0 - w_sup
            fused = np.clip(w_sup * p_sup + w_ano * s_ano, 0.0, 1.0)
            score = score_fn(y_arr, fused)
            logger.debug(
                "w_sup=%.2f  w_ano=%.2f  %s=%.5f", w_sup, w_ano, metric, score
            )
            if score > best_score:
                best_score = score
                best_w_sup = w_sup

        best_w_ano = 1.0 - best_w_sup
        self.set_weights(best_w_sup, best_w_ano)
        logger.info(
            "Best weights by %s: supervised=%.2f, anomaly=%.2f (score=%.5f)",
            metric,
            best_w_sup,
            best_w_ano,
            best_score,
        )
        return (best_w_sup, best_w_ano)

    # ─── walk-forward evaluation with ADWIN ──────────────────────────
    def evaluate_with_drift(
        self,
        X_temporal_splits: List[Union[np.ndarray, pd.DataFrame]],
        y_temporal_splits: List[Union[np.ndarray, pd.Series]],
        adwin_delta: Optional[float] = None,
    ) -> Tuple[List[WindowMetrics], List[DriftEvent]]:
        """Walk-forward evaluation with ADWIN drift monitoring.

        For each temporal window the method:
        1. Generates fused predictions.
        2. Streams the per-sample *false-positive indicator* into ADWIN.
        3. When ADWIN flags a change-point, switches to drift-mode weights
           and re-scores the remaining samples in the window.
        4. Records per-window metrics and drift events.

        Parameters
        ----------
        X_temporal_splits : list of array-like
            One feature matrix per temporal window (chronological order).
        y_temporal_splits : list of array-like
            Corresponding label arrays.
        adwin_delta : float, optional
            ADWIN sensitivity (overrides ``self.adwin_delta``).

        Returns
        -------
        window_metrics : list of WindowMetrics
        drift_events : list of DriftEvent
        """
        self._check_is_fitted()
        delta = adwin_delta if adwin_delta is not None else self.adwin_delta
        grace_period: int = config.DRIFT.get("grace_period", 100)

        adwin = ADWIN(delta=delta)
        all_metrics: List[WindowMetrics] = []
        all_drift_events: List[DriftEvent] = []

        # Start in stable mode
        self.set_drift_mode(False)

        for win_idx, (X_win, y_win) in enumerate(
            zip(X_temporal_splits, y_temporal_splits)
        ):
            X_arr = np.asarray(X_win)
            y_arr = np.asarray(y_win).ravel()
            n = len(y_arr)

            logger.info(
                "── Window %d  |  %d samples  |  fraud-rate %.4f ──",
                win_idx,
                n,
                y_arr.mean(),
            )

            # --- generate scores with current weights ---
            fraud_prob = self.predict_proba(X_arr)[:, 1]
            y_pred = (fraud_prob >= self._threshold).astype(int)

            drift_in_window = False

            # Stream false-positive indicator into ADWIN
            for i in range(n):
                # FP indicator: predicted fraud on a legitimate sample
                is_fp = int(y_pred[i] == 1 and y_arr[i] == 0)

                # Feed to ADWIN after grace period
                if i >= grace_period:
                    adwin.update(is_fp)

                    if adwin.drift_detected:
                        # Compute current rolling FPR from predictions so far
                        preds_so_far = y_pred[: i + 1]
                        labels_so_far = y_arr[: i + 1]
                        legit_mask = labels_so_far == 0
                        current_fpr = (
                            float(preds_so_far[legit_mask].sum())
                            / max(legit_mask.sum(), 1)
                        )

                        weight_before = self.weights
                        self.set_drift_mode(True)
                        drift_in_window = True

                        event = DriftEvent(
                            window_index=win_idx,
                            sample_index=i,
                            fpr_at_detection=current_fpr,
                            weight_before=weight_before,
                            weight_after=self.weights,
                        )
                        all_drift_events.append(event)
                        logger.warning(
                            "ADWIN drift @ window %d, sample %d  "
                            "(FPR=%.4f)",
                            win_idx,
                            i,
                            current_fpr,
                        )

                        # Re-score remaining samples with new weights
                        remaining = X_arr[i + 1 :]
                        if len(remaining) > 0:
                            new_probs = self.predict_proba(remaining)[:, 1]
                            fraud_prob[i + 1 :] = new_probs
                            y_pred[i + 1 :] = (
                                new_probs >= self._threshold
                            ).astype(int)

                        # Reset ADWIN for the new regime
                        adwin = ADWIN(delta=delta)

            # --- compute window-level metrics ---
            wm = WindowMetrics(
                window_index=win_idx,
                n_samples=n,
                drift_detected=drift_in_window,
                weights_used=self.weights,
            )
            try:
                wm.roc_auc = float(roc_auc_score(y_arr, fraud_prob))
            except ValueError:
                wm.roc_auc = None
            try:
                wm.pr_auc = float(average_precision_score(y_arr, fraud_prob))
            except ValueError:
                wm.pr_auc = None

            # FPR at current threshold
            legit = y_arr == 0
            if legit.sum() > 0:
                wm.fpr_at_threshold = float(y_pred[legit].sum() / legit.sum())

            all_metrics.append(wm)
            logger.info(
                "Window %d results: ROC-AUC=%.4f  PR-AUC=%.4f  "
                "FPR=%.4f  drift=%s",
                win_idx,
                wm.roc_auc or 0.0,
                wm.pr_auc or 0.0,
                wm.fpr_at_threshold or 0.0,
                wm.drift_detected,
            )

        self.drift_log_ = all_drift_events
        return all_metrics, all_drift_events

    # ─── internal helpers ────────────────────────────────────────────
    def _get_anomaly_scores_raw(self, X: np.ndarray) -> np.ndarray:
        """Return raw anomaly scores (higher = more anomalous).

        Delegates to :meth:`AnomalyDetector.get_normalized_scores` if
        available, otherwise falls back to negated ``score_samples``.
        """
        if hasattr(self.anomaly_model, "get_normalized_scores"):
            return self.anomaly_model.get_normalized_scores(X)
        # Fallback: negate sklearn IsolationForest scores
        return -self.anomaly_model.score_samples(X)

    def _get_normalized_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores normalised to [0, 1] via fusion scaler.

        If the anomaly model already provides normalised scores via
        ``get_normalized_scores``, those are used directly.  Otherwise
        the fusion layer's own ``_anomaly_scaler`` is applied.
        """
        if hasattr(self.anomaly_model, "get_normalized_scores"):
            return self.anomaly_model.get_normalized_scores(X)

        raw = -self.anomaly_model.score_samples(X)
        if self._anomaly_scaler is not None:
            normed = self._anomaly_scaler.transform(raw.reshape(-1, 1)).ravel()
            return np.clip(normed, 0.0, 1.0)
        return raw

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "HybridFraudFusionClassifier is not fitted. Call fit() first."
            )

    def __repr__(self) -> str:
        mode = "DRIFT" if self._is_drift_mode else "stable"
        return (
            f"HybridFraudFusionClassifier("
            f"w_sup={self.w_supervised:.2f}, "
            f"w_ano={self.w_anomaly:.2f}, "
            f"mode={mode}, "
            f"fitted={self._is_fitted})"
        )

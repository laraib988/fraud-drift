"""
Concept drift detection and temporal walk-forward splitting.

Provides tools for detecting concept drift in financial fraud data streams
using ADWIN (Adaptive Windowing), temporal walk-forward cross-validation,
and synthetic drift injection for controlled experiments.

References:
    Bifet, A., & Gavalda, R. (2007). Learning from time-changing data
    with adaptive windowing. In SDM (pp. 443-448).
"""

import sys
import logging
from pathlib import Path
from typing import Generator, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from river.drift import ADWIN

# Project config ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# TemporalWindowSplitter
# ═══════════════════════════════════════════════════════════

class TemporalWindowSplitter:
    """Walk-forward temporal splitter for time-ordered fraud data.

    Divides the dataset into ``n_windows`` ordered by the temporal column.
    Each iteration uses *all previous windows* as training data and the
    *current window* as the test set, mimicking real-world deployment
    where the model is periodically retrained on accumulated history.

    Parameters
    ----------
    n_windows : int
        Number of temporal windows to create.
    temporal_col : str
        Name of the column containing the temporal ordering variable
        (e.g., ``"TransactionDT"``).
    min_window_size : int, optional
        Minimum number of samples required per window.  If a window
        would have fewer samples, a ``ValueError`` is raised during
        ``split()``.  Default is ``1000``.

    Examples
    --------
    >>> splitter = TemporalWindowSplitter(n_windows=5, temporal_col="TransactionDT")
    >>> for X_train, X_test, y_train, y_test in splitter.split(X, y):
    ...     model.fit(X_train, y_train)
    ...     predictions = model.predict(X_test)
    """

    def __init__(
        self,
        n_windows: int,
        temporal_col: str,
        min_window_size: int = 1000,
    ) -> None:
        if n_windows < 2:
            raise ValueError("n_windows must be >= 2 (need at least 1 train + 1 test window)")
        self.n_windows = n_windows
        self.temporal_col = temporal_col
        self.min_window_size = min_window_size

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """Generate walk-forward train/test splits ordered by time.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.  Must contain ``self.temporal_col``.
        y : pd.Series
            Target vector aligned with ``X``.

        Yields
        ------
        train_idx : np.ndarray
            1D array of integer indices for training.
        test_idx : np.ndarray
            1D array of integer indices for testing.

        Raises
        ------
        ValueError
            If any window is smaller than ``min_window_size`` or if
            ``temporal_col`` is not found in ``X``.
        """
        if self.temporal_col not in X.columns:
            raise ValueError(
                f"Temporal column '{self.temporal_col}' not found in X. "
                f"Available columns: {list(X.columns[:10])}..."
            )

        # Sort by temporal column to guarantee chronological order
        sort_idx = X[self.temporal_col].argsort().values

        # Compute window boundaries using quantile-based splits
        # We need (self.n_windows + 1) windows so we get exactly self.n_windows splits.
        # This means we need (self.n_windows + 2) boundary points.
        n_samples = len(X)
        boundaries = np.linspace(0, n_samples, self.n_windows + 2, dtype=int)

        logger.info(
            "Splitting %d samples into %d windows (min size=%d)",
            n_samples,
            self.n_windows + 1,
            self.min_window_size,
        )

        # Validate window sizes (gracefully scale min_window_size if dataset is small)
        effective_min_size = self.min_window_size
        max_possible_window = n_samples // (self.n_windows + 1)
        if max_possible_window < effective_min_size:
            effective_min_size = max(max_possible_window - 10, 10)
            logger.warning(
                "Dataset size (%d) is too small to support n_windows=%d with min_window_size=%d. "
                "Temporarily reducing effective min_window_size to %d.",
                n_samples, self.n_windows, self.min_window_size, effective_min_size
            )

        for i in range(self.n_windows + 1):
            window_size = boundaries[i + 1] - boundaries[i]
            if window_size < effective_min_size:
                raise ValueError(
                    f"Window {i} has {window_size} samples, below "
                    f"minimum of {effective_min_size}. Consider "
                    f"reducing n_windows or min_window_size."
                )

        # Yield walk-forward splits: train on all previous, test on current
        for test_window_idx in range(1, self.n_windows + 1):
            train_end = boundaries[test_window_idx]
            test_start = boundaries[test_window_idx]
            test_end = boundaries[test_window_idx + 1]

            train_idx = sort_idx[:train_end]
            test_idx = sort_idx[test_start:test_end]

            logger.info(
                "Window %d/%d  →  train=%d samples, test=%d samples",
                test_window_idx,
                self.n_windows,
                len(train_idx),
                len(test_idx),
            )

            yield train_idx, test_idx


# ═══════════════════════════════════════════════════════════
# DriftMonitor
# ═══════════════════════════════════════════════════════════

class DriftMonitor:
    """Online concept drift detector backed by ADWIN.

    Wraps River's ADWIN algorithm to provide a convenient interface
    for monitoring prediction error streams.  ADWIN automatically
    detects changes in the mean of the stream by maintaining a
    variable-length window with statistical guarantees.

    Parameters
    ----------
    delta : float, optional
        Confidence parameter for ADWIN.  Smaller values make the
        detector more sensitive.  Default is ``0.002``.
    grace_period : int, optional
        Number of initial samples to skip before monitoring for
        drift, avoiding false alarms during warm-up.  Default is
        ``100``.

    Attributes
    ----------
    _sample_count : int
        Running count of observations processed.
    _drift_log : list
        Recorded drift events as ``(sample_index, drift_type)`` tuples.

    Examples
    --------
    >>> monitor = DriftMonitor(delta=0.002, grace_period=100)
    >>> for error in error_stream:
    ...     monitor.update(error)
    ...     if monitor.drift_detected:
    ...         print(f"Drift at sample {monitor._sample_count}")
    """

    def __init__(
        self,
        delta: float = 0.002,
        grace_period: int = 100,
    ) -> None:
        self.delta = delta
        self.grace_period = grace_period
        self._adwin = ADWIN(delta=delta)
        self._sample_count: int = 0
        self._drift_log: List[Tuple[int, str]] = []
        self._drift_flag: bool = False

        logger.info(
            "DriftMonitor initialised (delta=%.4f, grace_period=%d)",
            delta,
            grace_period,
        )

    def update(self, error_value: float) -> None:
        """Feed a single observation error to the ADWIN detector.

        Parameters
        ----------
        error_value : float
            Binary error indicator (0 = correct, 1 = incorrect) or
            continuous error metric for the latest observation.
        """
        self._sample_count += 1
        self._drift_flag = False

        # Feed to ADWIN
        self._adwin.update(error_value)

        # Only flag drift after grace period
        if self._sample_count > self.grace_period and self._adwin.drift_detected:
            self._drift_flag = True
            drift_type = "concept_drift"
            self._drift_log.append((self._sample_count, drift_type))
            logger.warning(
                "DRIFT DETECTED at sample %d (delta=%.4f)",
                self._sample_count,
                self.delta,
            )

    @property
    def drift_detected(self) -> bool:
        """Whether ADWIN has flagged drift on the most recent update.

        Returns
        -------
        bool
            ``True`` if drift was detected on the last call to ``update()``.
        """
        return self._drift_flag

        self._drift_flag = False
        logger.info("DriftMonitor reset")

    def get_drift_log(self) -> List[Tuple[int, str]]:
        """Return the recorded drift events.

        Returns
        -------
        list of (int, str)
            Each entry is ``(sample_index, drift_type)`` where
            ``drift_type`` is ``'concept_drift'``.
        """
        return list(self._drift_log)


# ═══════════════════════════════════════════════════════════
# inject_drift
# ═══════════════════════════════════════════════════════════

def inject_drift(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    drift_start_ratio: float = 0.6,
    drift_type: Literal["sudden", "gradual"] = "sudden",
) -> Tuple[Union[pd.DataFrame, np.ndarray], Union[pd.Series, np.ndarray]]:
    """Artificially inject concept drift for controlled experiments.

    Modifies feature distributions after ``drift_start_ratio`` of the
    data to simulate concept drift.  Two modes are supported:

    * **Sudden**: All features after the drift point are shifted and
      scaled instantaneously, and a fraction of labels are flipped.
    * **Gradual**: Changes are phased in linearly over the remaining
      samples, simulating a smooth distribution shift.

    Parameters
    ----------
    X : pd.DataFrame | np.ndarray
        Feature matrix.
    y : pd.Series | np.ndarray
        Labels.
    drift_start_ratio : float, optional
        Fraction of the dataset after which drift begins.
        Must be in ``(0, 1)``.  Default is ``0.6``.
    drift_type : {'sudden', 'gradual'}, optional
        Type of drift to inject.  Default is ``'sudden'``.

    Returns
    -------
    X_drifted : pd.DataFrame | np.ndarray
        Modified feature matrix with injected drift.
    y_drifted : pd.Series | np.ndarray
        Modified labels.
    """
    if not 0 < drift_start_ratio < 1:
        raise ValueError(
            f"drift_start_ratio must be in (0, 1), got {drift_start_ratio}"
        )
    if drift_type not in ("sudden", "gradual"):
        raise ValueError(
            f"drift_type must be 'sudden' or 'gradual', got '{drift_type}'"
        )

    # Keep track of return types
    is_pandas = isinstance(X, pd.DataFrame)
    
    if is_pandas:
        X_df = X.copy()
        y_ser = y.copy()
    else:
        X_df = pd.DataFrame(X)
        y_ser = pd.Series(y)

    y_drifted_vals = y_ser.values.copy().astype(np.int32)
    n_samples = len(X_df)
    drift_point = int(n_samples * drift_start_ratio)

    rng = np.random.RandomState(config.RANDOM_SEED)

    logger.info(
        "Injecting %s drift at sample %d / %d (ratio=%.2f)",
        drift_type,
        drift_point,
        n_samples,
        drift_start_ratio,
    )

    # Get numeric columns (excluding time/index metadata)
    numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ("TransactionDT", "Time")]

    n_drift_samples = n_samples - drift_point

    if not numeric_cols:
        logger.warning("No numeric columns found to inject drift into.")
    else:
        # Compute standard deviations of training region
        feature_stds = X_df[numeric_cols].iloc[:drift_point].std(axis=0).values
        feature_stds = np.where(np.isnan(feature_stds) | (feature_stds == 0), 1.0, feature_stds)

        if drift_type == "sudden":
            # Shift features by 2 standard deviations and scale by 1.5x
            shift = 2.0 * feature_stds
            drift_part = X_df[numeric_cols].iloc[drift_point:].values
            perturbed = (drift_part + shift) * 1.5
            X_df.loc[X_df.index[drift_point:], numeric_cols] = perturbed

            # Flip 20% of labels in the drift region
            n_flip = int(0.2 * n_drift_samples)
            if n_drift_samples > 0:
                flip_indices = rng.choice(
                    np.arange(drift_point, n_samples),
                    size=n_flip,
                    replace=False,
                )
                y_drifted_vals[flip_indices] = 1 - y_drifted_vals[flip_indices]

        elif drift_type == "gradual":
            # Linearly increase perturbation strength from 0 to full
            drift_part = X_df[numeric_cols].iloc[drift_point:].values.copy()
            for i in range(n_drift_samples):
                alpha = (i + 1) / n_drift_samples
                shift = alpha * 2.0 * feature_stds
                scale = 1.0 + alpha * 0.5
                drift_part[i] = (drift_part[i] + shift) * scale
            X_df.loc[X_df.index[drift_point:], numeric_cols] = drift_part

            # Flip labels with increasing probability (0% -> 20%)
            for i in range(n_drift_samples):
                alpha = (i + 1) / n_drift_samples
                if rng.random() < alpha * 0.2:
                    idx = drift_point + i
                    y_drifted_vals[idx] = 1 - y_drifted_vals[idx]

    y_drifted_ser = pd.Series(y_drifted_vals, index=y_ser.index, name=y_ser.name)

    n_labels_changed = int(np.sum(y_ser.values != y_drifted_vals))
    logger.info(
        "Drift injected: %d labels flipped (%.2f%% of drift region)",
        n_labels_changed,
        100 * n_labels_changed / max(1, n_samples - drift_point),
    )

    if is_pandas:
        return X_df, y_drifted_ser
    else:
        return X_df.values, y_drifted_vals

"""
Comprehensive evaluation metrics for fraud detection.

Provides fraud-specific metrics including PR-AUC, cost-sensitive
scoring, FPR-constrained thresholds, temporal stability analysis,
and inference latency measurement.
"""

import sys
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

# Project config ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)


def compute_all_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    cost_matrix: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Compute a comprehensive suite of fraud detection metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels (0 = legitimate, 1 = fraud).
    y_proba : np.ndarray
        Predicted probabilities for the positive (fraud) class.
    threshold : float, optional
        Decision threshold for converting probabilities to binary
        predictions.  Default is ``0.5``.
    cost_matrix : dict, optional
        Cost parameters with keys ``'cost_fp'``, ``'cost_fn'``, and
        ``'savings_tp'``.  If ``None``, uses the project config.

    Returns
    -------
    dict
        Metric name → value mapping.  Keys include:

        - ``pr_auc``, ``f1``, ``mcc``
        - ``fpr``, ``tpr`` (detection rate), ``precision``, ``recall``
        - ``brier_score``, ``expected_cost``
        - ``tp``, ``fp``, ``tn``, ``fn``
        - ``threshold``
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)

    # Confusion matrix components
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    # Rates
    n_positive = tp + fn
    n_negative = tn + fp
    tpr = tp / n_positive if n_positive > 0 else 0.0
    fpr = fp / n_negative if n_negative > 0 else 0.0

    # Core classification metrics
    pr_auc = average_precision_score(y_true, y_proba)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_proba)

    # Cost-sensitive expected cost
    if cost_matrix is None:
        cost_matrix = config.EVALUATION.get("cost_matrix", {})
    cost_fp = cost_matrix.get("cost_fp", 20)
    cost_fn = cost_matrix.get("cost_fn", 150)
    savings_tp = cost_matrix.get("savings_tp", 100)

    expected_cost = (
        fp * cost_fp + fn * cost_fn - tp * savings_tp
    ) / max(len(y_true), 1)

    results = {
        "pr_auc": float(pr_auc),
        "f1": float(f1),
        "mcc": float(mcc),
        "fpr": float(fpr),
        "tpr": float(tpr),
        "precision": float(precision),
        "recall": float(recall),
        "brier_score": float(brier),
        "expected_cost": float(expected_cost),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }

    logger.info(
        "Metrics computed: PR-AUC=%.4f, F1=%.4f, MCC=%.4f, "
        "FPR=%.4f, TPR=%.4f, Cost=%.2f",
        pr_auc, f1, mcc, fpr, tpr, expected_cost,
    )

    return results


def compute_fpr_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_fpr: float,
) -> Tuple[float, float, float]:
    """Find the decision threshold that achieves a target FPR.

    Uses the ROC curve to find the highest threshold whose
    corresponding FPR is at or below ``target_fpr``.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels.
    y_proba : np.ndarray
        Predicted probabilities for the positive class.
    target_fpr : float
        Desired maximum false-positive rate (e.g., ``0.01`` for 1%).

    Returns
    -------
    threshold : float
        Optimal threshold achieving the target FPR.
    actual_fpr : float
        Actual FPR at the chosen threshold.
    tpr_at_threshold : float
        True-positive rate (detection rate) at the chosen threshold.

    Raises
    ------
    ValueError
        If ``target_fpr`` is not in ``(0, 1]``.
    """
    if not 0 < target_fpr <= 1:
        raise ValueError(f"target_fpr must be in (0, 1], got {target_fpr}")

    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_proba)

    # Find the index where FPR is just at or below target
    valid_mask = fpr_arr <= target_fpr
    if not np.any(valid_mask):
        # If no threshold achieves the target, use the lowest FPR
        best_idx = 0
        logger.warning(
            "No threshold achieves FPR <= %.4f; using lowest FPR=%.4f",
            target_fpr,
            fpr_arr[0],
        )
    else:
        # Among valid indices, pick the one with highest TPR
        valid_indices = np.where(valid_mask)[0]
        best_idx = valid_indices[np.argmax(tpr_arr[valid_indices])]

    # roc_curve thresholds array is one shorter or has a sentinel;
    # handle edge case
    if best_idx >= len(thresholds):
        best_idx = len(thresholds) - 1

    threshold = float(thresholds[best_idx])
    actual_fpr = float(fpr_arr[best_idx])
    tpr_at_threshold = float(tpr_arr[best_idx])

    logger.info(
        "FPR constraint: target=%.4f → threshold=%.6f, "
        "actual FPR=%.4f, TPR=%.4f",
        target_fpr,
        threshold,
        actual_fpr,
        tpr_at_threshold,
    )

    return threshold, actual_fpr, tpr_at_threshold


def compute_temporal_stability(
    metrics_per_window: List[Dict[str, float]],
) -> Dict[str, float]:
    """Compute stability metrics across temporal windows.

    Parameters
    ----------
    metrics_per_window : list of dict
        List of metric dictionaries (one per window), each containing
        at least ``'f1'`` and ``'pr_auc'``.

    Returns
    -------
    dict
        ``'f1_std'``: standard deviation of F1 across windows
        (stability index),
        ``'f1_mean'``: mean F1,
        ``'pr_auc_std'``: standard deviation of PR-AUC,
        ``'pr_auc_mean'``: mean PR-AUC,
        ``'degradation_rate'``: linear slope of F1 over windows
        (negative = degrading performance).
    """
    if not metrics_per_window:
        logger.warning("Empty metrics list passed to compute_temporal_stability")
        return {
            "f1_std": float("nan"),
            "f1_mean": float("nan"),
            "pr_auc_std": float("nan"),
            "pr_auc_mean": float("nan"),
            "degradation_rate": float("nan"),
        }

    f1_values = np.array([m.get("f1", 0.0) for m in metrics_per_window])
    pr_auc_values = np.array([m.get("pr_auc", 0.0) for m in metrics_per_window])

    # Linear regression slope as degradation rate
    if len(f1_values) >= 2:
        x = np.arange(len(f1_values))
        coeffs = np.polyfit(x, f1_values, 1)
        degradation_rate = float(coeffs[0])
    else:
        degradation_rate = 0.0

    results = {
        "f1_std": float(np.std(f1_values)),
        "f1_mean": float(np.mean(f1_values)),
        "pr_auc_std": float(np.std(pr_auc_values)),
        "pr_auc_mean": float(np.mean(pr_auc_values)),
        "degradation_rate": degradation_rate,
    }

    logger.info(
        "Temporal stability: F1=%.4f±%.4f, PR-AUC=%.4f±%.4f, "
        "degradation=%.6f/window",
        results["f1_mean"],
        results["f1_std"],
        results["pr_auc_mean"],
        results["pr_auc_std"],
        degradation_rate,
    )

    return results


def measure_inference_time(
    model: Any,
    X_sample: np.ndarray,
    n_repeats: int = 10,
) -> Dict[str, float]:
    """Measure average inference latency.

    Runs ``predict_proba`` (or ``predict``) ``n_repeats`` times and
    reports the mean per-sample latency in milliseconds.

    Parameters
    ----------
    model : Any
        Trained model with ``predict_proba`` or ``predict`` method.
    X_sample : np.ndarray
        Feature matrix to use for timing.  A small representative
        batch (e.g., 1000 rows) is typical.
    n_repeats : int, optional
        Number of inference runs to average.  Default is ``100``.

    Returns
    -------
    dict
        ``'mean_latency_ms'``: mean per-sample latency in ms,
        ``'std_latency_ms'``: standard deviation of per-sample latency,
        ``'total_samples'``: number of samples per batch,
        ``'n_repeats'``: number of repetitions used.
    """
    predict_fn = (
        model.predict_proba
        if hasattr(model, "predict_proba")
        else model.predict
    )

    n_samples = len(X_sample)

    # Warm-up run (JIT compilation, cache warming)
    _ = predict_fn(X_sample)

    latencies: List[float] = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        _ = predict_fn(X_sample)
        elapsed = time.perf_counter() - start
        per_sample_ms = (elapsed / n_samples) * 1000.0
        latencies.append(per_sample_ms)

    latencies_arr = np.array(latencies)

    results = {
        "mean_latency_ms": float(np.mean(latencies_arr)),
        "std_latency_ms": float(np.std(latencies_arr)),
        "total_samples": n_samples,
        "n_repeats": n_repeats,
    }

    logger.info(
        "Inference latency: %.4f ± %.4f ms/sample (%d repeats, %d samples)",
        results["mean_latency_ms"],
        results["std_latency_ms"],
        n_repeats,
        n_samples,
    )

    return results

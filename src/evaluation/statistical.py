"""
Statistical validation for fraud detection model comparisons.

Provides non-parametric statistical tests (Friedman, Nemenyi post-hoc),
bootstrapped confidence intervals, and publication-ready results
formatting for rigorous experimental validation.

References:
    Demsar, J. (2006). Statistical comparisons of classifiers over
    multiple data sets. JMLR 7, pp. 1-30.
"""

import sys
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# Project config ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)


def friedman_test(
    results_matrix: np.ndarray,
) -> Tuple[float, float]:
    """Friedman non-parametric test for comparing multiple classifiers.

    Tests the null hypothesis that all classifiers perform equally
    across multiple datasets/folds.

    Parameters
    ----------
    results_matrix : np.ndarray
        Matrix of shape ``(n_datasets, n_classifiers)`` where each
        entry is a performance metric (e.g., F1-score).  Rows are
        datasets/folds, columns are classifiers.

    Returns
    -------
    statistic : float
        Friedman chi-squared test statistic.
    p_value : float
        p-value for the test.

    Raises
    ------
    ValueError
        If fewer than 3 classifiers or 2 datasets are provided.

    Notes
    -----
    A significant result (p < α) indicates that at least one
    classifier is significantly different from the others.  Follow
    up with ``nemenyi_posthoc()`` for pairwise comparisons.
    """
    results_matrix = np.asarray(results_matrix, dtype=float)

    n_datasets, n_classifiers = results_matrix.shape
    if n_classifiers < 3:
        raise ValueError(
            f"Friedman test requires >= 3 classifiers, got {n_classifiers}. "
            "Use Wilcoxon signed-rank test for 2 classifiers."
        )
    if n_datasets < 2:
        raise ValueError(
            f"Friedman test requires >= 2 datasets/folds, got {n_datasets}."
        )

    # scipy expects each group as a separate array
    groups = [results_matrix[:, i] for i in range(n_classifiers)]
    statistic, p_value = stats.friedmanchisquare(*groups)

    logger.info(
        "Friedman test: χ²=%.4f, p=%.6f (%d datasets × %d classifiers)",
        statistic,
        p_value,
        n_datasets,
        n_classifiers,
    )

    return float(statistic), float(p_value)


def nemenyi_posthoc(
    results_matrix: np.ndarray,
    model_names: List[str],
) -> pd.DataFrame:
    """Nemenyi post-hoc pairwise comparison test.

    After a significant Friedman test, this performs all pairwise
    comparisons using the Nemenyi test to identify which specific
    pairs of classifiers differ significantly.

    Parameters
    ----------
    results_matrix : np.ndarray
        Matrix of shape ``(n_datasets, n_classifiers)``.
    model_names : list of str
        Names of the classifiers (length must match columns).

    Returns
    -------
    pd.DataFrame
        Symmetric DataFrame of p-values for each pairwise comparison.
        Diagonal entries are ``1.0``.

    Raises
    ------
    ValueError
        If dimensions are inconsistent.

    Notes
    -----
    Uses average ranks and the critical difference (CD) based on the
    Studentized range distribution.  The implementation computes
    approximate p-values from the rank differences.
    """
    results_matrix = np.asarray(results_matrix, dtype=float)
    n_datasets, n_classifiers = results_matrix.shape

    if len(model_names) != n_classifiers:
        raise ValueError(
            f"model_names length ({len(model_names)}) != "
            f"n_classifiers ({n_classifiers})"
        )
    if n_datasets < 2:
        raise ValueError(
            f"Need >= 2 datasets/folds for post-hoc test, got {n_datasets}"
        )

    # Compute average ranks (rank each row independently)
    ranks = np.zeros_like(results_matrix)
    for i in range(n_datasets):
        ranks[i] = stats.rankdata(-results_matrix[i])  # Descending: best = rank 1

    avg_ranks = ranks.mean(axis=0)

    # Nemenyi critical difference
    # q_alpha for the Studentized range statistic
    # Using approximation: CD = q_alpha * sqrt(k*(k+1) / (6*N))
    k = n_classifiers
    n = n_datasets

    # Compute pairwise p-values using the normal approximation
    # of the rank difference distribution
    se = np.sqrt(k * (k + 1) / (6.0 * n))

    p_value_matrix = np.ones((n_classifiers, n_classifiers))

    for i in range(n_classifiers):
        for j in range(i + 1, n_classifiers):
            rank_diff = abs(avg_ranks[i] - avg_ranks[j])
            # z-statistic for the rank difference
            z = rank_diff / (se * np.sqrt(2))
            # Two-sided p-value
            p_val = 2.0 * (1.0 - stats.norm.cdf(z))
            p_value_matrix[i, j] = p_val
            p_value_matrix[j, i] = p_val

    df = pd.DataFrame(p_value_matrix, index=model_names, columns=model_names)

    logger.info(
        "Nemenyi post-hoc test: %d pairwise comparisons computed. "
        "Average ranks: %s",
        n_classifiers * (n_classifiers - 1) // 2,
        dict(zip(model_names, np.round(avg_ranks, 3))),
    )

    return df


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute bootstrapped confidence interval for a metric.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels.
    y_proba : np.ndarray
        Predicted probabilities.
    metric_fn : callable
        Function ``f(y_true, y_proba) -> float`` computing the metric.
    n_bootstrap : int, optional
        Number of bootstrap iterations.  Default is ``1000``.
    ci_level : float, optional
        Confidence level (e.g., ``0.95`` for 95% CI).  Default is ``0.95``.

    Returns
    -------
    mean : float
        Mean of the bootstrap distribution.
    lower : float
        Lower bound of the confidence interval.
    upper : float
        Upper bound of the confidence interval.

    Raises
    ------
    ValueError
        If inputs have different lengths or too few samples.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    if len(y_true) != len(y_proba):
        raise ValueError(
            f"y_true and y_proba must have same length, "
            f"got {len(y_true)} and {len(y_proba)}"
        )
    if len(y_true) < 10:
        raise ValueError(
            f"Too few samples for bootstrap ({len(y_true)}). Need >= 10."
        )

    rng = np.random.RandomState(config.RANDOM_SEED)
    n_samples = len(y_true)
    bootstrap_scores: List[float] = []

    for i in range(n_bootstrap):
        idx = rng.randint(0, n_samples, size=n_samples)
        y_true_boot = y_true[idx]
        y_proba_boot = y_proba[idx]

        # Ensure both classes are present in the bootstrap sample
        if len(np.unique(y_true_boot)) < 2:
            continue

        try:
            score = metric_fn(y_true_boot, y_proba_boot)
            bootstrap_scores.append(score)
        except Exception as e:
            logger.debug("Bootstrap iteration %d failed: %s", i, e)
            continue

    if len(bootstrap_scores) < n_bootstrap * 0.5:
        logger.warning(
            "Only %d / %d bootstrap iterations succeeded",
            len(bootstrap_scores),
            n_bootstrap,
        )

    scores_arr = np.array(bootstrap_scores)
    alpha = 1.0 - ci_level
    lower = float(np.percentile(scores_arr, 100 * alpha / 2))
    upper = float(np.percentile(scores_arr, 100 * (1 - alpha / 2)))
    mean = float(np.mean(scores_arr))

    logger.info(
        "Bootstrap CI (%.0f%%): %.4f [%.4f, %.4f] (%d iterations)",
        ci_level * 100,
        mean,
        lower,
        upper,
        len(bootstrap_scores),
    )

    return mean, lower, upper


def format_results_table(
    all_results: Dict[str, Dict[str, Tuple[float, float, float]]],
    model_names: List[str],
    metric_names: List[str],
) -> pd.DataFrame:
    """Format experiment results as a publication-ready DataFrame.

    Parameters
    ----------
    all_results : dict
        Nested dict ``{model_name: {metric_name: (mean, lower, upper)}}``.
        The inner tuple contains the point estimate and CI bounds.
    model_names : list of str
        Ordered list of model names (rows).
    metric_names : list of str
        Ordered list of metric names (columns).

    Returns
    -------
    pd.DataFrame
        DataFrame with models as rows and metrics as columns.  Each
        cell is formatted as ``"mean ± half_width"`` (e.g.,
        ``"0.9234 ± 0.0081"``).

    Examples
    --------
    >>> results = {
    ...     "XGBoost": {"PR-AUC": (0.85, 0.82, 0.88), "F1": (0.72, 0.69, 0.75)},
    ...     "LightGBM": {"PR-AUC": (0.83, 0.80, 0.86), "F1": (0.70, 0.67, 0.73)},
    ... }
    >>> df = format_results_table(results, ["XGBoost", "LightGBM"], ["PR-AUC", "F1"])
    """
    rows: List[Dict[str, str]] = []

    for model in model_names:
        row: Dict[str, str] = {"Model": model}
        model_results = all_results.get(model, {})

        for metric in metric_names:
            if metric in model_results:
                mean, lower, upper = model_results[metric]
                half_width = (upper - lower) / 2.0
                row[metric] = f"{mean:.4f} ± {half_width:.4f}"
            else:
                row[metric] = "—"

        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.set_index("Model")

    logger.info(
        "Results table formatted: %d models × %d metrics",
        len(model_names),
        len(metric_names),
    )

    return df

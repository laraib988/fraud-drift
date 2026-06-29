"""
Publication-quality plotting for fraud detection analysis.

Provides matplotlib/seaborn-based functions for generating
publication-ready figures at 300 DPI, including PR curves,
confusion matrices, drift performance timelines, model
comparisons, cost-benefit tradeoff curves, and threshold
analysis plots.
"""

import sys
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

# Project config ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)

DPI = config.SHAP_CONFIG.get("plot_dpi", 300)


# ═══════════════════════════════════════════════════════════
# Global publication styling
# ═══════════════════════════════════════════════════════════

def set_publication_style() -> None:
    """Set matplotlib/seaborn style for publication-quality figures.

    Configures serif fonts, appropriate font sizes, grid styling,
    and high-resolution output suitable for academic papers.
    """
    plt.rcParams.update({
        # Font
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        # Figure
        "figure.figsize": (8, 5),
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        # Axes
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        # Lines
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        # Legend
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",
    })

    sns.set_palette("colorblind")
    logger.info("Publication style set")


# ═══════════════════════════════════════════════════════════
# Precision-Recall curves
# ═══════════════════════════════════════════════════════════

def plot_pr_curves(
    y_true: np.ndarray,
    predictions_dict: Dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """Plot Precision-Recall curves for multiple models.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels.
    predictions_dict : dict
        ``{model_name: y_proba}`` mapping.
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name, y_proba in predictions_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        ax.plot(recall, precision, label=f"{model_name} (AP={ap:.4f})")

    # Baseline: prevalence
    prevalence = np.mean(y_true)
    ax.axhline(y=prevalence, color="gray", linestyle=":", linewidth=1,
               label=f"Baseline (prevalence={prevalence:.4f})")

    ax.set_xlabel("Recall (Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1.02])
    ax.set_ylim([0, 1.02])

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info("PR curves saved → %s", save_path)


# ═══════════════════════════════════════════════════════════
# Confusion matrix heatmap
# ═══════════════════════════════════════════════════════════

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> None:
    """Plot a heatmap confusion matrix.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix of shape ``(n_classes, n_classes)``.
    class_names : list of str
        Class labels (e.g., ``["Legitimate", "Fraud"]``).
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", save_path)


# ═══════════════════════════════════════════════════════════
# Drift performance timeline
# ═══════════════════════════════════════════════════════════

def plot_drift_performance(
    metrics_per_window: List[Dict[str, float]],
    window_labels: List[str],
    drift_points: List[int],
    save_path: Path,
) -> None:
    """Plot metrics across time windows with drift markers.

    Parameters
    ----------
    metrics_per_window : list of dict
        Metric dicts per window, each containing at least ``'f1'``,
        ``'pr_auc'``, and ``'recall'``.
    window_labels : list of str
        Labels for the x-axis (one per window).
    drift_points : list of int
        Window indices where drift was detected (vertical lines).
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(metrics_per_window))

    # Plot each available metric
    metric_keys = ["f1", "pr_auc", "recall", "precision"]
    metric_labels = ["F1-Score", "PR-AUC", "Recall", "Precision"]
    markers = ["o", "s", "^", "D"]

    for key, label, marker in zip(metric_keys, metric_labels, markers):
        values = [m.get(key, float("nan")) for m in metrics_per_window]
        if any(not np.isnan(v) for v in values):
            ax.plot(x, values, marker=marker, label=label, markersize=7)

    # Drift markers
    for dp in drift_points:
        if 0 <= dp < len(metrics_per_window):
            ax.axvline(x=dp, color="red", linestyle="--", alpha=0.7,
                       linewidth=1.5, label="Drift" if dp == drift_points[0] else "")

    ax.set_xticks(x)
    ax.set_xticklabels(window_labels, rotation=45, ha="right")
    ax.set_xlabel("Time Window")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Across Temporal Windows")
    ax.legend(loc="lower left")
    ax.set_ylim([0, 1.05])

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info("Drift performance plot saved → %s", save_path)


# ═══════════════════════════════════════════════════════════
# HFFL weight evolution
# ═══════════════════════════════════════════════════════════

def plot_weight_evolution(
    weight_log: List[Dict[str, float]],
    drift_points: List[int],
    save_path: Path,
) -> None:
    """Plot how HFFL fusion weights change over time.

    Parameters
    ----------
    weight_log : list of dict
        Each dict has ``'w_supervised'`` and ``'w_anomaly'`` keys,
        one entry per time step or window.
    drift_points : list of int
        Indices where drift was detected.
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))

    x = np.arange(len(weight_log))
    w_sup = [w.get("w_supervised", 0.0) for w in weight_log]
    w_anom = [w.get("w_anomaly", 0.0) for w in weight_log]

    ax.plot(x, w_sup, label="Supervised Weight", marker="o", markersize=4)
    ax.plot(x, w_anom, label="Anomaly Weight", marker="s", markersize=4)

    # Shade areas
    ax.fill_between(x, w_sup, alpha=0.15)
    ax.fill_between(x, w_anom, alpha=0.15)

    # Drift markers
    for dp in drift_points:
        if 0 <= dp < len(weight_log):
            ax.axvline(x=dp, color="red", linestyle="--", alpha=0.7,
                       linewidth=1.5,
                       label="Drift" if dp == drift_points[0] else "")

    ax.set_xlabel("Time Step / Window")
    ax.set_ylabel("Weight")
    ax.set_title("HFFL Fusion Weight Evolution")
    ax.legend(loc="center right")
    ax.set_ylim([-0.05, 1.05])

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info("Weight evolution plot saved → %s", save_path)


# ═══════════════════════════════════════════════════════════
# Model comparison grouped bar chart
# ═══════════════════════════════════════════════════════════

def plot_model_comparison_bar(
    results_df: pd.DataFrame,
    metric_name: str,
    save_path: Path,
) -> None:
    """Grouped bar chart comparing models on a given metric.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with model names as index and metric columns.
        Values can be floats or ``"mean ± ci"`` strings.
    metric_name : str
        Column name of the metric to plot.
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Parse "mean ± ci" strings if needed
    values: List[float] = []
    errors: List[float] = []
    model_names: List[str] = list(results_df.index)

    for model in model_names:
        cell = results_df.loc[model, metric_name]
        if isinstance(cell, str) and "±" in cell:
            parts = cell.split("±")
            values.append(float(parts[0].strip()))
            errors.append(float(parts[1].strip()))
        elif isinstance(cell, (int, float)):
            values.append(float(cell))
            errors.append(0.0)
        else:
            values.append(0.0)
            errors.append(0.0)

    x = np.arange(len(model_names))
    colors = sns.color_palette("colorblind", len(model_names))

    bars = ax.bar(x, values, yerr=errors if any(e > 0 for e in errors) else None,
                  capsize=5, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=30, ha="right")
    ax.set_ylabel(metric_name)
    ax.set_title(f"Model Comparison — {metric_name}")

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info("Model comparison bar chart saved → %s", save_path)


# ═══════════════════════════════════════════════════════════
# Cost-benefit tradeoff curve
# ═══════════════════════════════════════════════════════════

def plot_cost_tradeoff(
    fpr_values: np.ndarray,
    tpr_values: np.ndarray,
    costs: np.ndarray,
    save_path: Path,
) -> None:
    """Plot the cost-benefit tradeoff curve.

    Shows how the expected cost changes as the decision threshold
    varies, plotting cost against FPR and TPR.

    Parameters
    ----------
    fpr_values : np.ndarray
        False-positive rates at each threshold.
    tpr_values : np.ndarray
        True-positive rates at each threshold.
    costs : np.ndarray
        Expected costs at each threshold.
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: Cost vs FPR
    ax1.plot(fpr_values, costs, color="steelblue", linewidth=2)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("Expected Cost ($)")
    ax1.set_title("Cost vs. False Positive Rate")

    # Mark minimum cost
    min_idx = np.argmin(costs)
    ax1.scatter(
        [fpr_values[min_idx]], [costs[min_idx]],
        color="red", s=100, zorder=5,
        label=f"Min cost={costs[min_idx]:.2f} @ FPR={fpr_values[min_idx]:.4f}",
    )
    ax1.legend()

    # Right panel: Cost vs TPR
    ax2.plot(tpr_values, costs, color="darkorange", linewidth=2)
    ax2.set_xlabel("True Positive Rate (Detection Rate)")
    ax2.set_ylabel("Expected Cost ($)")
    ax2.set_title("Cost vs. Detection Rate")
    ax2.scatter(
        [tpr_values[min_idx]], [costs[min_idx]],
        color="red", s=100, zorder=5,
        label=f"Min cost @ TPR={tpr_values[min_idx]:.4f}",
    )
    ax2.legend()

    fig.suptitle("Cost-Benefit Tradeoff Analysis", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info("Cost tradeoff plot saved → %s", save_path)


# ═══════════════════════════════════════════════════════════
# Threshold analysis
# ═══════════════════════════════════════════════════════════

def plot_threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    save_path: Path,
) -> None:
    """Plot Precision, Recall, and F1 vs. decision threshold.

    Sweeps through thresholds from 0 to 1 and plots how each
    metric changes, helping identify the optimal operating point.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels.
    y_proba : np.ndarray
        Predicted probabilities for the positive class.
    save_path : Path
        File path to save the figure.
    """
    set_publication_style()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)

    thresholds = np.linspace(0.01, 0.99, 200)
    precisions: List[float] = []
    recalls: List[float] = []
    f1_scores: List[float] = []

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        p = precision_score(y_true, y_pred, zero_division=0)
        r = recall_score(y_true, y_pred, zero_division=0)
        f = f1_score(y_true, y_pred, zero_division=0)
        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precisions, label="Precision", linestyle="-")
    ax.plot(thresholds, recalls, label="Recall", linestyle="--")
    ax.plot(thresholds, f1_scores, label="F1-Score", linestyle="-.", linewidth=2.2)

    # Mark the optimal F1 threshold
    best_idx = int(np.argmax(f1_scores))
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    ax.axvline(x=best_threshold, color="gray", linestyle=":", alpha=0.6)
    ax.scatter(
        [best_threshold], [best_f1], color="red", s=80, zorder=5,
        label=f"Best F1={best_f1:.4f} @ t={best_threshold:.3f}",
    )

    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 vs. Threshold")
    ax.legend(loc="center left")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)
    logger.info(
        "Threshold analysis plot saved → %s (best F1=%.4f @ t=%.3f)",
        save_path,
        best_f1,
        best_threshold,
    )

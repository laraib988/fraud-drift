"""
SHAP-based model explainability for fraud detection.

Provides a unified interface for computing SHAP values, generating
global and local explanation plots, measuring feature stability
across temporal windows, and producing automated explainability reports.

References:
    Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to
    interpreting model predictions. In NeurIPS (pp. 4765-4774).
"""

import sys
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CI/servers
import matplotlib.pyplot as plt

# Project config ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)

# Publication styling
DPI = config.SHAP_CONFIG.get("plot_dpi", 300)
PLOT_FORMAT = config.SHAP_CONFIG.get("plot_format", "png")


class SHAPExplainer:
    """SHAP-based explainability wrapper with auto model-type detection.

    Supports tree-based models (XGBoost, LightGBM, RandomForest,
    sklearn GBT) via ``TreeExplainer`` and falls back to
    ``KernelExplainer`` for arbitrary models.

    Parameters
    ----------
    model : Any
        Trained model object.  Must expose ``predict`` or
        ``predict_proba``.
    max_samples : int, optional
        Maximum number of test samples to explain (subsampled if
        the test set is larger).  Default is ``10000``.
    background_samples : int, optional
        Number of background samples for ``KernelExplainer``.
        Ignored when ``TreeExplainer`` is used.  Default is ``100``.

    Examples
    --------
    >>> explainer = SHAPExplainer(model)
    >>> sv = explainer.compute_shap_values(X_test)
    >>> explainer.plot_global_importance(sv, feature_names, save_path)
    """

    # Model classes that support TreeExplainer
    _TREE_MODEL_TYPES: Tuple[str, ...] = (
        "XGBClassifier",
        "LGBMClassifier",
        "RandomForestClassifier",
        "GradientBoostingClassifier",
        "ExtraTreesClassifier",
        "XGBRFClassifier",
        "CatBoostClassifier",
        "DecisionTreeClassifier",
    )

    def __init__(
        self,
        model: Any,
        max_samples: int = 10000,
        background_samples: int = 100,
    ) -> None:
        self.model = model
        self.max_samples = max_samples
        self.background_samples = background_samples
        self._explainer: Optional[shap.Explainer] = None

        logger.info(
            "SHAPExplainer initialised for %s (max_samples=%d, bg=%d)",
            type(model).__name__,
            max_samples,
            background_samples,
        )

    def _is_tree_model(self) -> bool:
        """Check whether the model supports SHAP TreeExplainer."""
        model_name = type(self.model).__name__
        return model_name in self._TREE_MODEL_TYPES

    def compute_shap_values(
        self,
        X_test: pd.DataFrame,
        y_test: Optional[pd.Series] = None,
    ) -> np.ndarray:
        """Compute SHAP values for the given test set.

        Automatically selects ``TreeExplainer`` for supported tree
        models, falling back to ``KernelExplainer`` otherwise.

        Parameters
        ----------
        X_test : pd.DataFrame
            Test feature matrix.
        y_test : pd.Series, optional
            Test labels (currently unused but reserved for future
            class-conditional explanations).

        Returns
        -------
        np.ndarray
            SHAP values of shape ``(n_samples, n_features)``.
            For binary classifiers, returns SHAP values for the
            positive (fraud) class.
        """
        # Sub-sample if needed
        if len(X_test) > self.max_samples:
            rng = np.random.RandomState(config.RANDOM_SEED)
            idx = rng.choice(len(X_test), self.max_samples, replace=False)
            X_subset = X_test.iloc[idx] if isinstance(X_test, pd.DataFrame) else X_test[idx]
            logger.info(
                "Sub-sampled test set from %d to %d for SHAP",
                len(X_test),
                self.max_samples,
            )
        else:
            X_subset = X_test

        if self._is_tree_model():
            logger.info("Using TreeExplainer for %s", type(self.model).__name__)
            self._explainer = shap.TreeExplainer(self.model)
        else:
            logger.info(
                "Using KernelExplainer for %s (bg=%d)",
                type(self.model).__name__,
                self.background_samples,
            )
            # Build background from test data
            bg_idx = np.random.RandomState(config.RANDOM_SEED).choice(
                len(X_subset),
                min(self.background_samples, len(X_subset)),
                replace=False,
            )
            background = (
                X_subset.iloc[bg_idx]
                if isinstance(X_subset, pd.DataFrame)
                else X_subset[bg_idx]
            )
            predict_fn = (
                self.model.predict_proba
                if hasattr(self.model, "predict_proba")
                else self.model.predict
            )
            self._explainer = shap.KernelExplainer(predict_fn, background)

        shap_values = self._explainer.shap_values(X_subset)

        # For binary classification, TreeExplainer may return a list
        # [class_0_shap, class_1_shap]; take the positive class.
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # Handle shap.Explanation objects
        if isinstance(shap_values, shap.Explanation):
            shap_values = shap_values.values

        logger.info("SHAP values computed: shape %s", shap_values.shape)
        return np.asarray(shap_values)

    # ───────────────────── Plotting methods ─────────────────────

    def plot_global_importance(
        self,
        shap_values: np.ndarray,
        feature_names: List[str],
        save_path: Path,
    ) -> None:
        """Generate a beeswarm (summary dot) plot of global importance.

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values of shape ``(n_samples, n_features)``.
        feature_names : list of str
            Feature names aligned with columns of ``shap_values``.
        save_path : Path
            File path to save the figure.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values,
            feature_names=feature_names,
            plot_type="dot",
            show=False,
            max_display=20,
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close()
        logger.info("Global importance beeswarm plot saved → %s", save_path)

    def plot_local_explanation(
        self,
        shap_values: np.ndarray,
        idx: int,
        feature_names: List[str],
        save_path: Path,
    ) -> None:
        """Generate a waterfall plot for a single prediction.

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values of shape ``(n_samples, n_features)``.
        idx : int
            Index of the sample to explain.
        feature_names : list of str
            Feature names.
        save_path : Path
            File path to save the figure.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Build an Explanation object for the waterfall plot
        if self._explainer is None:
            raise RuntimeError(
                "Must call compute_shap_values() before plot_local_explanation()"
            )

        base_value = (
            self._explainer.expected_value
            if not isinstance(self._explainer.expected_value, (list, np.ndarray))
            else self._explainer.expected_value[1]
        )

        explanation = shap.Explanation(
            values=shap_values[idx],
            base_values=base_value,
            feature_names=feature_names,
        )

        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close()
        logger.info("Local waterfall plot (idx=%d) saved → %s", idx, save_path)

    def plot_summary_bar(
        self,
        shap_values: np.ndarray,
        feature_names: List[str],
        top_k: int = 15,
        save_path: Optional[Path] = None,
    ) -> None:
        """Bar chart of mean |SHAP| values (top-K features).

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values of shape ``(n_samples, n_features)``.
        feature_names : list of str
            Feature names.
        top_k : int, optional
            Number of top features to display.  Default is ``15``.
        save_path : Path, optional
            File path to save the figure.  If ``None``, saves to
            the default figures directory.
        """
        if save_path is None:
            save_path = config.FIGURES_DIR / f"shap_summary_bar.{PLOT_FORMAT}"
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values,
            feature_names=feature_names,
            plot_type="bar",
            show=False,
            max_display=top_k,
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=DPI, bbox_inches="tight")
        plt.close()
        logger.info("Summary bar plot (top %d) saved → %s", top_k, save_path)

    # ───────────────── Feature stability analysis ─────────────────

    def compute_feature_stability(
        self,
        shap_values_per_window: List[np.ndarray],
        feature_names: Optional[List[str]] = None,
        top_k: int = 15,
    ) -> Dict[str, Any]:
        """Measure stability of top-K features across temporal windows.

        Uses pairwise Jaccard similarity between the top-K feature
        sets of consecutive windows to quantify how stable the model's
        feature reliance is over time.

        Parameters
        ----------
        shap_values_per_window : list of np.ndarray
            List of SHAP value arrays, one per temporal window.  Each
            array has shape ``(n_samples_i, n_features)``.
        feature_names : list of str, optional
            Feature names corresponding to the indices.
        top_k : int, optional
            Number of top features to compare.  Default is ``15``.

        Returns
        -------
        dict
            ``'jaccard_per_pair'``: list of pairwise Jaccard scores,
            ``'mean_jaccard'``: average Jaccard similarity,
            ``'top_features_per_window'``: list of top-K features per window,
            ``'stable_features'``: list of features present in top-K of all windows.
        """
        if len(shap_values_per_window) < 2:
            logger.warning(
                "Need >= 2 windows for stability analysis, got %d",
                len(shap_values_per_window),
            )
            return {
                "jaccard_per_pair": [],
                "mean_jaccard": float("nan"),
                "top_features_per_window": [],
                "stable_features": [],
            }

        top_features_per_window: List[set] = []
        for sv in shap_values_per_window:
            mean_abs = np.abs(sv).mean(axis=0)
            top_indices = set(np.argsort(mean_abs)[-top_k:])
            top_features_per_window.append(top_indices)

        jaccard_scores: List[float] = []
        for i in range(len(top_features_per_window) - 1):
            set_a = top_features_per_window[i]
            set_b = top_features_per_window[i + 1]
            intersection = len(set_a & set_b)
            union = len(set_a | set_b)
            jaccard = intersection / union if union > 0 else 0.0
            jaccard_scores.append(jaccard)

        mean_jaccard = float(np.mean(jaccard_scores))

        logger.info(
            "Feature stability: mean Jaccard=%.4f across %d pairs",
            mean_jaccard,
            len(jaccard_scores),
        )

        stable_indices = set.intersection(*top_features_per_window) if top_features_per_window else set()

        if feature_names is not None:
            stable_features = [feature_names[idx] for idx in stable_indices if idx < len(feature_names)]
            top_features_mapped = [
                [feature_names[idx] for idx in s if idx < len(feature_names)]
                for s in top_features_per_window
            ]
        else:
            stable_features = list(stable_indices)
            top_features_mapped = [list(s) for s in top_features_per_window]

        return {
            "jaccard_per_pair": jaccard_scores,
            "mean_jaccard": mean_jaccard,
            "top_features_per_window": top_features_mapped,
            "stable_features": stable_features,
        }

    # ────────────────── Automated report generation ──────────────────

    def generate_report(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        feature_names: List[str],
        output_dir: Path,
    ) -> Dict[str, Any]:
        """Generate all SHAP plots and return summary metrics.

        Produces global importance (beeswarm), summary bar, and local
        explanation plots (for the first fraud and non-fraud samples),
        saving them to ``output_dir``.

        Parameters
        ----------
        X_test : pd.DataFrame
            Test feature matrix.
        y_test : pd.Series
            Test labels.
        feature_names : list of str
            Feature names.
        output_dir : Path
            Directory for saving generated plots.

        Returns
        -------
        dict
            ``'shap_values'``: the computed SHAP array,
            ``'mean_abs_shap'``: mean |SHAP| per feature,
            ``'top_features'``: list of top feature names,
            ``'plot_paths'``: dict of generated plot file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Generating SHAP report → %s", output_dir)

        # 1. Compute SHAP values
        shap_values = self.compute_shap_values(X_test, y_test)

        # 2. Global importance
        beeswarm_path = output_dir / f"shap_beeswarm.{PLOT_FORMAT}"
        self.plot_global_importance(shap_values, feature_names, beeswarm_path)

        # 3. Summary bar
        bar_path = output_dir / f"shap_summary_bar.{PLOT_FORMAT}"
        top_k = config.SHAP_CONFIG.get("top_k_features", 15)
        self.plot_summary_bar(shap_values, feature_names, top_k=top_k, save_path=bar_path)

        # 4. Local explanation for first fraud and non-fraud
        plot_paths: Dict[str, str] = {
            "beeswarm": str(beeswarm_path),
            "summary_bar": str(bar_path),
        }

        y_arr = np.asarray(y_test)
        fraud_indices = np.where(y_arr == 1)[0]
        legit_indices = np.where(y_arr == 0)[0]

        if len(fraud_indices) > 0:
            fraud_path = output_dir / f"shap_waterfall_fraud.{PLOT_FORMAT}"
            self.plot_local_explanation(
                shap_values, int(fraud_indices[0]), feature_names, fraud_path
            )
            plot_paths["waterfall_fraud"] = str(fraud_path)

        if len(legit_indices) > 0:
            legit_path = output_dir / f"shap_waterfall_legit.{PLOT_FORMAT}"
            self.plot_local_explanation(
                shap_values, int(legit_indices[0]), feature_names, legit_path
            )
            plot_paths["waterfall_legit"] = str(legit_path)

        # 5. Summary metrics
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[::-1][:top_k]
        top_features = [feature_names[i] for i in top_indices]

        logger.info(
            "SHAP report complete: %d plots generated, top feature = '%s'",
            len(plot_paths),
            top_features[0] if top_features else "N/A",
        )

        return {
            "shap_values": shap_values,
            "mean_abs_shap": mean_abs_shap,
            "top_features": top_features,
            "plot_paths": plot_paths,
        }

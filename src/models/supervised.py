"""
supervised.py – Supervised Ensemble Models
==========================================

Provides a factory function (``get_model``) for individual classifiers and
a ``SupervisedEnsemble`` class that trains multiple gradient-boosted /
bagged classifiers and combines their outputs via soft voting.

All hyper-parameters are sourced from the project-level ``config.py``.
"""

from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ── project config import ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config  # noqa: E402

logger = logging.getLogger(__name__)

# ── internal mapping from name → sklearn-compatible class ──────────────
_MODEL_REGISTRY: Dict[str, type] = {
    "RandomForest": RandomForestClassifier,
    "XGBoost": XGBClassifier,
    "LightGBM": LGBMClassifier,
    "LogisticRegression": LogisticRegression,
}


# ======================================================================
# Factory function
# ======================================================================
def get_model(
    name: str,
    params: Optional[Dict[str, Any]] = None,
    cost_sensitive: bool = False,
) -> BaseEstimator:
    """Return a configured classifier instance.

    Parameters
    ----------
    name : str
        One of ``'RandomForest'``, ``'XGBoost'``, ``'LightGBM'``.
    params : dict, optional
        If supplied, these **override** the defaults in ``config.MODEL_PARAMS``.
    cost_sensitive : bool, default False
        When *True*, the cost-sensitive overrides from
        ``config.COST_SENSITIVE_OVERRIDES`` are merged on top.

    Returns
    -------
    sklearn-compatible estimator

    Raises
    ------
    ValueError
        If *name* is not in the registry.
    """
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Choose from {list(_MODEL_REGISTRY)}."
        )

    # start from config defaults
    base_params: Dict[str, Any] = copy.deepcopy(config.MODEL_PARAMS.get(name, {}))

    # layer on cost-sensitive overrides
    if cost_sensitive and name in config.COST_SENSITIVE_OVERRIDES:
        base_params.update(config.COST_SENSITIVE_OVERRIDES[name])
        logger.info("Applied cost-sensitive overrides for %s.", name)

    # layer on caller-supplied overrides
    if params:
        base_params.update(params)

    model = _MODEL_REGISTRY[name](**base_params)
    logger.info("Created %s model with %d parameters.", name, len(base_params))
    return model


# ======================================================================
# SupervisedEnsemble
# ======================================================================
class SupervisedEnsemble(BaseEstimator, ClassifierMixin):
    """Soft-voting ensemble over multiple supervised classifiers.

    Parameters
    ----------
    model_names : list of str
        Names of the base classifiers (keys in ``config.MODEL_PARAMS``).
    voting : str, default ``'soft'``
        Voting strategy.  Only ``'soft'`` is currently supported.
    cost_sensitive : bool, default False
        Forward to ``get_model`` so each base learner uses the
        cost-sensitive overrides defined in ``config``.

    Examples
    --------
    >>> ens = SupervisedEnsemble()
    >>> ens.fit(X_train, y_train)
    >>> probas = ens.predict_proba(X_test)
    """

    def __init__(
        self,
        model_names: List[str] | None = None,
        voting: str = "soft",
        cost_sensitive: bool = False,
    ) -> None:
        self.model_names = model_names or ["RandomForest", "XGBoost", "LightGBM"]
        self.voting = voting
        self.cost_sensitive = cost_sensitive

        self.models_: Dict[str, BaseEstimator] = {}
        self._is_fitted: bool = False

    # ── fit ─────────────────────────────────────────────────────────
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> "SupervisedEnsemble":
        """Train all base models.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        sample_weight : array-like of shape (n_samples,), optional

        Returns
        -------
        self
        """
        X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        self.models_ = {}
        for name in self.model_names:
            logger.info("Training base model: %s …", name)
            model = get_model(name, cost_sensitive=self.cost_sensitive)
            fit_params: Dict[str, Any] = {}
            if sample_weight is not None:
                fit_params["sample_weight"] = sample_weight
            model.fit(X_arr, y_arr, **fit_params)
            self.models_[name] = model
            logger.info("Finished training %s.", name)

        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = X_arr.shape[1]
        self._is_fitted = True
        return self

    # ── predict_proba ───────────────────────────────────────────────
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Average probability predictions from all base models.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        probas : ndarray of shape (n_samples, 2)
            Columns are [P(class=0), P(class=1)].
        """
        self._check_is_fitted()
        X_arr = np.asarray(X)

        model_probas = []
        for model in self.models_.values():
            p = model.predict_proba(X_arr)
            if p.ndim == 1:
                p = np.column_stack([1 - p, p])
            elif p.shape[1] == 1:
                classes = getattr(model, "classes_", [0])
                if len(classes) > 0 and classes[0] == 1:
                    p = np.column_stack([1 - p[:, 0], p[:, 0]])
                else:
                    p = np.column_stack([p[:, 0], np.zeros_like(p[:, 0])])
            model_probas.append(p)

        probas_stack = np.stack(model_probas, axis=0)
        # shape (n_models, n_samples, 2) → mean over axis 0
        return probas_stack.mean(axis=0)

    # ── predict ─────────────────────────────────────────────────────
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Binary predictions using *threshold* on P(fraud).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        threshold : float, default 0.5

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
        """
        fraud_prob = self.predict_proba(X)[:, 1]
        return (fraud_prob >= threshold).astype(np.int32)

    # ── get_individual_predictions ──────────────────────────────────
    def get_individual_predictions(
        self, X: Union[np.ndarray, pd.DataFrame]
    ) -> Dict[str, np.ndarray]:
        """Return per-model fraud probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        dict
            ``{model_name: ndarray of shape (n_samples,)}``
        """
        self._check_is_fitted()
        X_arr = np.asarray(X)
        return {
            name: model.predict_proba(X_arr)[:, 1]
            for name, model in self.models_.items()
        }

    # ── get_feature_importances ─────────────────────────────────────
    def get_feature_importances(self) -> np.ndarray:
        """Feature importances averaged across all base models.

        Returns
        -------
        importances : ndarray of shape (n_features,)
        """
        self._check_is_fitted()
        importance_stack = np.stack(
            [model.feature_importances_ for model in self.models_.values()],
            axis=0,
        )
        avg_importance = importance_stack.mean(axis=0)
        logger.debug(
            "Averaged feature importances from %d models.", len(self.models_)
        )
        return avg_importance

    # ── helpers ─────────────────────────────────────────────────────
    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "SupervisedEnsemble is not fitted yet. Call fit() first."
            )

    def __repr__(self) -> str:
        return (
            f"SupervisedEnsemble(models={self.model_names}, "
            f"voting='{self.voting}', fitted={self._is_fitted})"
        )


def safe_predict_proba(model, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """Safely extract P(fraud) (class 1), handling single-class training folds."""
    probas = model.predict_proba(X)
    if probas.ndim == 1:
        return probas
    if probas.shape[1] == 1:
        classes = getattr(model, "classes_", [0])
        if len(classes) > 0 and classes[0] == 1:
            return probas[:, 0]
        return np.zeros(probas.shape[0], dtype=float)
    return probas[:, 1]


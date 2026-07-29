"""
Experiment: SHAP Explainability Analysis
==========================================
Generates global and local SHAP explanations for the HFFL model.
Analyzes feature stability across temporal windows.

Usage:
    python experiments/run_explainability.py
    python experiments/run_explainability.py --use-synthetic --sample-size 5000
"""

import sys
import argparse
import logging
import json
import numpy as np
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data.download import generate_synthetic_data
from src.data.preprocess import FraudPreprocessor
from src.data.balance import apply_smote
from src.models.supervised import SupervisedEnsemble
from src.models.anomaly import AnomalyDetector
from src.models.fusion import HybridFraudFusionClassifier
from src.explainability.shap_analysis import SHAPExplainer
from src.drift.detector import TemporalWindowSplitter
from src.visualization.plots import set_publication_style

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("explainability_experiment")


def parse_args():
    parser = argparse.ArgumentParser(description="Run SHAP explainability experiments")
    parser.add_argument("--use-synthetic", action="store_true")
    parser.add_argument("--sample-size", type=int, default=50000)
    parser.add_argument("--dataset", type=str, default="ulb_european", choices=["ieee_cis", "ulb_european", "paysim", "creditcard"])
    parser.add_argument("--n-windows", type=int, default=3, help="Number of temporal windows for stability")
    parser.add_argument("--max-shap-samples", type=int, default=5000, help="Max samples for SHAP computation")
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("=" * 70)
    logger.info("EXPERIMENT: SHAP Explainability Analysis")
    logger.info("=" * 70)

    # ── Load Data ──
    if args.use_synthetic:
        logger.info(f"Generating synthetic data (n={args.sample_size})...")
        X, y, temporal_col = generate_synthetic_data(
            n_samples=args.sample_size,
            n_features=config.SYNTHETIC["n_features"],
            fraud_rate=config.SYNTHETIC["fraud_rate"],
            n_temporal_windows=args.n_windows,
            random_state=config.RANDOM_SEED,
        )
    else:
        logger.info(f"Loading {args.dataset} dataset...")
        if args.dataset == "ieee_cis":
            from src.data.download import load_ieee_cis
            X, y, temporal_col = load_ieee_cis(config.RAW_DATA_DIR)
        elif args.dataset == "paysim":
            from src.data.download import load_paysim
            X, y, temporal_col = load_paysim(config.RAW_DATA_DIR, sample_size=args.sample_size)
        else:
            from src.data.download import load_ulb_european
            X, y, temporal_col = load_ulb_european(config.RAW_DATA_DIR, sample_size=args.sample_size)

    logger.info(f"Dataset shape: {X.shape} | Fraud rate: {y.mean():.4f}")

    # ── Preprocess ──
    preprocessor = FraudPreprocessor()
    X_processed = preprocessor.fit_transform(X, y)
    feature_names = (
        X_processed.columns.tolist()
        if hasattr(X_processed, "columns")
        else [f"feature_{i}" for i in range(X_processed.shape[1])]
    )
    logger.info(f"Preprocessed shape: {X_processed.shape} | Features: {len(feature_names)}")

    # ── Temporal Splits for Stability Analysis ──
    splitter = TemporalWindowSplitter(
        n_windows=args.n_windows,
        temporal_col=temporal_col if temporal_col in X.columns else None,
        min_window_size=config.DRIFT["min_window_size"],
    )

    shap_values_per_window = []
    window_reports = []

    set_publication_style()

    for window_id, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        logger.info(f"\n{'─' * 50}")
        logger.info(f"TEMPORAL WINDOW {window_id + 1}/{args.n_windows}")

        X_train = X_processed.iloc[train_idx] if hasattr(X_processed, 'iloc') else X_processed[train_idx]
        X_test = X_processed.iloc[test_idx] if hasattr(X_processed, 'iloc') else X_processed[test_idx]
        y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
        y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]

        # Limit SHAP samples
        n_shap = min(args.max_shap_samples, len(X_test))
        X_shap = X_test.iloc[:n_shap] if hasattr(X_test, 'iloc') else X_test[:n_shap]
        y_shap = y_test.iloc[:n_shap] if hasattr(y_test, 'iloc') else y_test[:n_shap]

        # ── Train XGBoost (primary model for SHAP) ──
        X_train_bal, y_train_bal = apply_smote(X_train, y_train)

        from src.models.supervised import get_model
        xgb_model = get_model("XGBoost", cost_sensitive=False)
        xgb_model.fit(X_train_bal, y_train_bal)

        # ── SHAP Analysis ──
        logger.info(f"  Computing SHAP values for {n_shap} samples...")
        explainer = SHAPExplainer(
            model=xgb_model,
            max_samples=n_shap,
            background_samples=config.SHAP_CONFIG["background_samples"],
        )

        shap_vals = explainer.compute_shap_values(X_shap)
        shap_values_per_window.append(shap_vals)

        # ── Generate Plots per Window ──
        window_dir = config.FIGURES_DIR / f"shap_window_{window_id + 1}"
        window_dir.mkdir(parents=True, exist_ok=True)

        report = explainer.generate_report(
            X_test=X_shap,
            y_test=y_shap,
            feature_names=feature_names,
            output_dir=window_dir,
        )
        window_reports.append(report)
        logger.info(f"  SHAP report generated at {window_dir}")

    # ── Feature Stability Across Windows ──
    if len(shap_values_per_window) > 1:
        logger.info(f"\n{'─' * 50}")
        logger.info("FEATURE STABILITY ANALYSIS")

        stability = explainer.compute_feature_stability(
            shap_values_per_window=shap_values_per_window,
            feature_names=feature_names,
            top_k=config.SHAP_CONFIG["top_k_features"],
        )
        logger.info(f"  Mean Jaccard Similarity (top-{config.SHAP_CONFIG['top_k_features']}): {stability['mean_jaccard']:.4f}")
        logger.info(f"  Stable features across all windows: {stability.get('stable_features', [])}")
    else:
        stability = {"mean_jaccard": None, "note": "Only 1 window; stability analysis requires 2+"}

    # ── Save Results ──
    results = {
        "window_reports": [
            {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
            for r in window_reports
        ],
        "stability": {k: v for k, v in stability.items() if not isinstance(v, np.ndarray)},
    }
    results_path = config.TABLES_DIR / "explainability_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {results_path}")

    logger.info("\n" + "=" * 70)
    logger.info("EXPLAINABILITY EXPERIMENT COMPLETE")
    logger.info("=" * 70)
    return results


if __name__ == "__main__":
    main()

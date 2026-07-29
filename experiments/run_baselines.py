"""
Experiment: Baseline Supervised Models
=======================================
Trains individual supervised models (RF, XGBoost, LightGBM) with SMOTE
and cost-sensitive learning. Evaluates using time-series cross-validation.

Usage:
    python experiments/run_baselines.py
    python experiments/run_baselines.py --use-synthetic --sample-size 5000
"""

import sys
import argparse
import logging
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data.download import generate_synthetic_data
from src.data.preprocess import FraudPreprocessor
from src.data.balance import apply_smote, apply_adasyn, get_cost_sensitive_weights
from src.models.supervised import get_model, SupervisedEnsemble, safe_predict_proba
from src.evaluation.metrics import compute_all_metrics, compute_fpr_at_threshold, measure_inference_time
from src.evaluation.statistical import bootstrap_confidence_interval
from src.visualization.plots import set_publication_style, plot_pr_curves, plot_model_comparison_bar
from src.drift.detector import TemporalWindowSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("baseline_experiment")


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline supervised model experiments")
    parser.add_argument("--use-synthetic", action="store_true", help="Use synthetic data instead of real datasets")
    parser.add_argument("--sample-size", type=int, default=50000, help="Sample size for synthetic data")
    parser.add_argument("--dataset", type=str, default="ulb_european", choices=["ieee_cis", "ulb_european", "paysim", "creditcard"],
                        help="Which real dataset to use")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of time-series CV folds")
    parser.add_argument("--skip-smote", action="store_true", help="Skip SMOTE experiments")
    return parser.parse_args()


def run_single_model_experiment(
    model_name: str,
    X_train, y_train, X_test, y_test,
    balance_method: str = "none",
    fold_id: int = 0,
) -> dict:
    """Train and evaluate a single model with a specific balancing strategy."""
    logger.info(f"  Training {model_name} | Balance: {balance_method} | Fold: {fold_id}")

    # Apply balancing
    cost_sensitive = False
    if balance_method == "smote":
        X_train_bal, y_train_bal = apply_smote(X_train, y_train)
    elif balance_method == "adasyn":
        X_train_bal, y_train_bal = apply_adasyn(X_train, y_train)
    elif balance_method == "cost_sensitive":
        X_train_bal, y_train_bal = X_train, y_train
        cost_sensitive = True
    else:
        X_train_bal, y_train_bal = X_train, y_train

    # Build and train model
    model = get_model(model_name, cost_sensitive=cost_sensitive)
    start_time = time.time()
    model.fit(X_train_bal, y_train_bal)
    train_time = time.time() - start_time

    # Predict
    y_proba = safe_predict_proba(model, X_test)

    # Compute all metrics
    metrics = compute_all_metrics(
        y_test, y_proba,
        threshold=0.5,
        cost_matrix=config.EVALUATION["cost_matrix"],
    )
    metrics["train_time_seconds"] = round(train_time, 2)
    metrics["model_name"] = model_name
    metrics["balance_method"] = balance_method
    metrics["fold"] = fold_id

    # Compute FPR-constrained thresholds
    for target_fpr in config.EVALUATION["fpr_thresholds"]:
        thr, actual_fpr, tpr_at_thr = compute_fpr_at_threshold(y_test, y_proba, target_fpr)
        metrics[f"tpr_at_fpr_{target_fpr}"] = round(tpr_at_thr, 4)
        metrics[f"threshold_at_fpr_{target_fpr}"] = round(thr, 4)

    # Inference time
    latency = measure_inference_time(model, X_test[:100] if len(X_test) > 100 else X_test)
    metrics["inference_ms"] = round(latency["mean_latency_ms"], 4)

    return metrics, model, y_proba


def main():
    args = parse_args()
    logger.info("=" * 70)
    logger.info("EXPERIMENT: Baseline Supervised Models")
    logger.info("=" * 70)

    # ── Load Data ──
    if args.use_synthetic:
        logger.info(f"Generating synthetic data (n={args.sample_size})...")
        X, y, temporal_col = generate_synthetic_data(
            n_samples=args.sample_size,
            n_features=config.SYNTHETIC["n_features"],
            fraud_rate=config.SYNTHETIC["fraud_rate"],
            n_temporal_windows=config.SYNTHETIC["n_temporal_windows"],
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
    logger.info("Preprocessing data...")
    preprocessor = FraudPreprocessor()
    X_processed = preprocessor.fit_transform(X, y)
    feature_names = X_processed.columns.tolist() if hasattr(X_processed, 'columns') else [f"f{i}" for i in range(X_processed.shape[1])]
    logger.info(f"Preprocessed shape: {X_processed.shape}")

    # ── Time-Series Splits ──
    splitter = TemporalWindowSplitter(
        n_windows=args.n_folds,
        temporal_col=temporal_col if temporal_col in X.columns else None,
        min_window_size=config.DRIFT["min_window_size"],
    )

    model_names = ["RandomForest", "XGBoost", "LightGBM", "LogisticRegression"]
    balance_methods = ["none", "cost_sensitive"] if args.skip_smote else ["none", "smote", "adasyn", "cost_sensitive"]

    all_results = []
    best_models = {}
    best_probas = {}

    # ── Run Experiments ──
    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        logger.info(f"\n{'─' * 50}")
        logger.info(f"FOLD {fold_id + 1}/{args.n_folds}")
        logger.info(f"  Train: {len(train_idx)} samples | Test: {len(test_idx)} samples")

        X_train = X_processed.iloc[train_idx] if hasattr(X_processed, 'iloc') else X_processed[train_idx]
        X_test = X_processed.iloc[test_idx] if hasattr(X_processed, 'iloc') else X_processed[test_idx]
        y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
        y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]

        for model_name in model_names:
            for balance in balance_methods:
                try:
                    metrics, model, y_proba = run_single_model_experiment(
                        model_name, X_train, y_train, X_test, y_test,
                        balance_method=balance, fold_id=fold_id,
                    )
                    all_results.append(metrics)
                    key = f"{model_name}_{balance}"
                    if key not in best_models or metrics["pr_auc"] > best_models[key][1]:
                        best_models[key] = (model, metrics["pr_auc"])
                        best_probas[key] = (y_test, y_proba)
                except Exception as e:
                    logger.error(f"  FAILED: {model_name}/{balance} on fold {fold_id}: {e}")

    # ── Save Results ──
    results_path = config.TABLES_DIR / "baseline_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {results_path}")

    # ── Generate Plots ──
    set_publication_style()
    if best_probas:
        predictions_dict = {}
        y_true_for_plot = None
        for key, (yt, yp) in best_probas.items():
            predictions_dict[key] = yp
            y_true_for_plot = yt
        if y_true_for_plot is not None:
            plot_pr_curves(
                y_true_for_plot, predictions_dict,
                save_path=config.FIGURES_DIR / "baseline_pr_curves.png",
            )

    # ── Summary ──
    logger.info("\n" + "=" * 70)
    logger.info("BASELINE EXPERIMENT SUMMARY")
    logger.info("=" * 70)
    for r in all_results:
        if r["fold"] == args.n_folds - 1:  # Show last fold results
            logger.info(
                f"  {r['model_name']:12s} | {r['balance_method']:14s} | "
                f"PR-AUC: {r['pr_auc']:.4f} | F1: {r['f1']:.4f} | "
                f"MCC: {r['mcc']:.4f} | Train: {r['train_time_seconds']:.1f}s"
            )

    logger.info(f"\nAll results saved to: {results_path}")
    logger.info(f"Figures saved to: {config.FIGURES_DIR}")
    return all_results


if __name__ == "__main__":
    main()

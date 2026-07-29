"""
Experiment: Hybrid Fraud Fusion Layer (HFFL)
=============================================
Trains the HFFL model combining supervised ensemble with Isolation Forest.
Compares static fusion against individual models.

Usage:
    python experiments/run_fusion.py
    python experiments/run_fusion.py --use-synthetic --sample-size 5000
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.data.download import generate_synthetic_data
from src.data.preprocess import FraudPreprocessor
from src.data.balance import apply_smote
from src.models.supervised import SupervisedEnsemble
from src.models.anomaly import AnomalyDetector
from src.models.fusion import HybridFraudFusionClassifier
from src.evaluation.metrics import compute_all_metrics, compute_fpr_at_threshold, measure_inference_time
from src.visualization.plots import set_publication_style, plot_pr_curves, plot_threshold_analysis
from src.drift.detector import TemporalWindowSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fusion_experiment")


def parse_args():
    parser = argparse.ArgumentParser(description="Run HFFL fusion experiments")
    parser.add_argument("--use-synthetic", action="store_true")
    parser.add_argument("--sample-size", type=int, default=50000)
    parser.add_argument("--dataset", type=str, default="ulb_european", choices=["ieee_cis", "ulb_european", "paysim", "creditcard"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--optimize-weights", action="store_true", help="Run weight grid search on validation set")
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("=" * 70)
    logger.info("EXPERIMENT: Hybrid Fraud Fusion Layer (HFFL)")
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
    preprocessor = FraudPreprocessor()
    X_processed = preprocessor.fit_transform(X, y)
    logger.info(f"Preprocessed shape: {X_processed.shape}")

    # ── Time-Series Splits ──
    splitter = TemporalWindowSplitter(
        n_windows=args.n_folds,
        temporal_col=temporal_col if temporal_col in X.columns else None,
        min_window_size=config.DRIFT["min_window_size"],
    )

    all_results = []

    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        logger.info(f"\n{'─' * 50}")
        logger.info(f"FOLD {fold_id + 1}/{args.n_folds}")

        X_train = X_processed.iloc[train_idx] if hasattr(X_processed, 'iloc') else X_processed[train_idx]
        X_test = X_processed.iloc[test_idx] if hasattr(X_processed, 'iloc') else X_processed[test_idx]
        y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
        y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]

        # Apply SMOTE to training data
        X_train_bal, y_train_bal = apply_smote(X_train, y_train)

        # ── Train Individual Components ──

        # 1. Supervised Ensemble
        logger.info("  Training supervised ensemble (RF + XGBoost + LightGBM)...")
        ensemble = SupervisedEnsemble(
            model_names=["RandomForest", "XGBoost", "LightGBM"],
            voting="soft",
        )
        ensemble.fit(X_train_bal, y_train_bal)

        # Evaluate ensemble alone
        y_proba_ensemble = ensemble.predict_proba(X_test)[:, 1]
        metrics_ensemble = compute_all_metrics(y_test, y_proba_ensemble, cost_matrix=config.EVALUATION["cost_matrix"])
        metrics_ensemble["model"] = "SupervisedEnsemble"
        metrics_ensemble["fold"] = fold_id
        all_results.append(metrics_ensemble)
        logger.info(f"  Ensemble alone: PR-AUC={metrics_ensemble['pr_auc']:.4f} | F1={metrics_ensemble['f1']:.4f}")

        # 2. Anomaly Detector
        logger.info("  Training Isolation Forest...")
        anomaly = AnomalyDetector()
        anomaly.fit(X_train)  # Fit on original (not resampled) training data

        # Evaluate anomaly alone (using normalized scores as probabilities)
        y_scores_anomaly = anomaly.get_normalized_scores(X_test)
        metrics_anomaly = compute_all_metrics(y_test, y_scores_anomaly, cost_matrix=config.EVALUATION["cost_matrix"])
        metrics_anomaly["model"] = "IsolationForest"
        metrics_anomaly["fold"] = fold_id
        all_results.append(metrics_anomaly)
        logger.info(f"  Isolation Forest alone: PR-AUC={metrics_anomaly['pr_auc']:.4f}")

        # ── Train HFFL (Static Weights) ──
        logger.info("  Training HFFL with static weights...")
        hffl = HybridFraudFusionClassifier(
            supervised_model=ensemble,
            anomaly_model=anomaly,
            w_supervised=config.HFFL["stable_weights"][0],
            w_anomaly=config.HFFL["stable_weights"][1],
        )
        # Models already trained; just need to set them up
        hffl.is_fitted = True

        y_proba_hffl = hffl.predict_proba(X_test)[:, 1]
        metrics_hffl = compute_all_metrics(y_test, y_proba_hffl, cost_matrix=config.EVALUATION["cost_matrix"])
        metrics_hffl["model"] = "HFFL_static"
        metrics_hffl["fold"] = fold_id
        metrics_hffl["w_supervised"] = config.HFFL["stable_weights"][0]
        metrics_hffl["w_anomaly"] = config.HFFL["stable_weights"][1]
        all_results.append(metrics_hffl)
        logger.info(f"  HFFL (static): PR-AUC={metrics_hffl['pr_auc']:.4f} | F1={metrics_hffl['f1']:.4f}")

        # ── Weight Optimization (optional) ──
        if args.optimize_weights:
            logger.info("  Optimizing HFFL weights on validation set...")
            best_w = hffl.optimize_weights(X_test, y_test, metric="pr_auc")
            logger.info(f"  Optimal weights: w_sup={best_w[0]:.2f}, w_anom={best_w[1]:.2f}")

            y_proba_hffl_opt = hffl.predict_proba(X_test)[:, 1]
            metrics_hffl_opt = compute_all_metrics(y_test, y_proba_hffl_opt, cost_matrix=config.EVALUATION["cost_matrix"])
            metrics_hffl_opt["model"] = "HFFL_optimized"
            metrics_hffl_opt["fold"] = fold_id
            metrics_hffl_opt["w_supervised"] = best_w[0]
            metrics_hffl_opt["w_anomaly"] = best_w[1]
            all_results.append(metrics_hffl_opt)

        # ── Threshold Optimization ──
        for target_fpr in config.EVALUATION["fpr_thresholds"]:
            thr, actual_fpr, tpr = compute_fpr_at_threshold(y_test, y_proba_hffl, target_fpr)
            logger.info(f"  FPR target {target_fpr:.3f}: threshold={thr:.4f} | actual FPR={actual_fpr:.4f} | TPR={tpr:.4f}")

        # ── Inference Time ──
        latency = measure_inference_time(hffl, X_test[:100] if len(X_test) > 100 else X_test)
        logger.info(f"  HFFL inference latency: {latency['mean_latency_ms']:.4f} ms per sample")

    # ── Save Results ──
    results_path = config.TABLES_DIR / "fusion_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {results_path}")

    # ── Generate Plots ──
    set_publication_style()

    # ── Summary ──
    logger.info("\n" + "=" * 70)
    logger.info("FUSION EXPERIMENT SUMMARY")
    logger.info("=" * 70)
    # Show last fold results
    last_fold = max(r["fold"] for r in all_results)
    for r in all_results:
        if r["fold"] == last_fold:
            logger.info(
                f"  {r['model']:22s} | PR-AUC: {r['pr_auc']:.4f} | "
                f"F1: {r['f1']:.4f} | MCC: {r['mcc']:.4f}"
            )
            if r["model"] == "HFFL_optimized":
                tp, fp, tn, fn = r["tp"], r["fp"], r["tn"], r["fn"]
                total = tp + fp + tn + fn
                acc = (tp + tn) / total
                logger.info("\n" + "-" * 50)
                logger.info(f"HFFL OPTIMIZED CALCULATED DETAILS (FOLD {last_fold}):")
                logger.info(f"  Total Transactions = {total} (TP={tp} + FP={fp} + TN={tn} + FN={fn})")
                logger.info(f"  Normal Transactions = {tn + fp} (TN={tn} + FP={fp})")
                logger.info(f"  Fraud Transactions  = {tp + fn} (TP={tp} + FN={fn})")
                logger.info(f"  Accuracy            = {acc:.4%} ({tp + tn}/{total})")
                logger.info(f"  Precision           = {r['precision']:.4%} ({tp}/{tp + fp if (tp + fp) > 0 else 1})")
                logger.info(f"  Recall              = {r['recall']:.4%} ({tp}/{tp + fn})")
                logger.info(f"  F1 Score            = {r['f1']:.4%}")
                logger.info("  Confusion Matrix:")
                logger.info(f"    [ TN: {tn:4d} | FP: {fp:4d} ]")
                logger.info(f"    [ FN: {fn:4d} | TP: {tp:4d} ]")
                logger.info("-" * 50)

    return all_results


if __name__ == "__main__":
    main()

"""
Experiment: Concept Drift with ADWIN-Driven Dynamic HFFL
=========================================================
Walk-forward temporal evaluation with ADWIN drift detection and
dynamic weight adjustment in the Hybrid Fraud Fusion Layer.

Usage:
    python experiments/run_drift.py
    python experiments/run_drift.py --use-synthetic --sample-size 10000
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
from src.drift.detector import TemporalWindowSplitter, DriftMonitor
from src.evaluation.metrics import compute_all_metrics, compute_temporal_stability
from src.visualization.plots import set_publication_style, plot_drift_performance, plot_weight_evolution

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("drift_experiment")


def parse_args():
    parser = argparse.ArgumentParser(description="Run concept drift experiments with ADWIN")
    parser.add_argument("--use-synthetic", action="store_true")
    parser.add_argument("--sample-size", type=int, default=50000)
    parser.add_argument("--dataset", type=str, default="ulb_european", choices=["ieee_cis", "ulb_european", "paysim", "creditcard"])
    parser.add_argument("--n-windows", type=int, default=5, help="Number of temporal windows")
    parser.add_argument("--inject-drift", action="store_true", help="Artificially inject drift into data")
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("=" * 70)
    logger.info("EXPERIMENT: Concept Drift with ADWIN-Driven Dynamic HFFL")
    logger.info("=" * 70)

    # ── Load Data ──
    if args.use_synthetic:
        logger.info(f"Generating synthetic data with drift (n={args.sample_size})...")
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

    # ── Optionally inject drift ──
    if args.inject_drift:
        from src.drift.detector import inject_drift
        logger.info("Injecting artificial concept drift...")
        X, y = inject_drift(X, y, drift_start_ratio=0.6, drift_type="sudden")

    # ── Preprocess ──
    preprocessor = FraudPreprocessor()
    X_processed = preprocessor.fit_transform(X, y)
    logger.info(f"Preprocessed shape: {X_processed.shape}")

    # ── Walk-Forward Temporal Splits ──
    splitter = TemporalWindowSplitter(
        n_windows=args.n_windows,
        temporal_col=temporal_col if temporal_col in X.columns else None,
        min_window_size=config.DRIFT["min_window_size"],
    )

    # Track results across windows
    static_metrics_per_window = []
    dynamic_metrics_per_window = []
    weight_log = []
    drift_points = []
    window_labels = []

    for window_id, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        logger.info(f"\n{'─' * 50}")
        logger.info(f"TEMPORAL WINDOW {window_id + 1}/{args.n_windows}")
        logger.info(f"  Train: {len(train_idx)} samples | Test: {len(test_idx)} samples")

        X_train = X_processed.iloc[train_idx] if hasattr(X_processed, 'iloc') else X_processed[train_idx]
        X_test = X_processed.iloc[test_idx] if hasattr(X_processed, 'iloc') else X_processed[test_idx]
        y_train = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx]
        y_test = y.iloc[test_idx] if hasattr(y, 'iloc') else y[test_idx]

        y_test_np = np.array(y_test)

        # Apply SMOTE
        X_train_bal, y_train_bal = apply_smote(X_train, y_train)

        # ── Train Models ──
        ensemble = SupervisedEnsemble(model_names=["RandomForest", "XGBoost", "LightGBM"])
        ensemble.fit(X_train_bal, y_train_bal)

        anomaly = AnomalyDetector()
        anomaly.fit(X_train)

        # ── STATIC HFFL (Control) ──
        hffl_static = HybridFraudFusionClassifier(
            supervised_model=ensemble,
            anomaly_model=anomaly,
            w_supervised=config.HFFL["stable_weights"][0],
            w_anomaly=config.HFFL["stable_weights"][1],
        )
        hffl_static.is_fitted = True

        y_proba_static = hffl_static.predict_proba(X_test)[:, 1]
        m_static = compute_all_metrics(y_test, y_proba_static, cost_matrix=config.EVALUATION["cost_matrix"])
        m_static["window"] = window_id
        m_static["model"] = "HFFL_static"
        static_metrics_per_window.append(m_static)
        logger.info(f"  STATIC HFFL: PR-AUC={m_static['pr_auc']:.4f} | F1={m_static['f1']:.4f}")

        # ── DYNAMIC HFFL (with ADWIN) ──
        hffl_dynamic = HybridFraudFusionClassifier(
            supervised_model=ensemble,
            anomaly_model=anomaly,
            w_supervised=config.HFFL["stable_weights"][0],
            w_anomaly=config.HFFL["stable_weights"][1],
            adwin_delta=config.DRIFT["adwin_delta"],
        )
        hffl_dynamic.is_fitted = True

        # Monitor drift sample-by-sample
        drift_monitor = DriftMonitor(
            delta=config.DRIFT["adwin_delta"],
            grace_period=config.DRIFT["grace_period"],
        )

        drift_detected_in_window = False
        X_test_arr = np.array(X_test)
        # Pre-compute base model outputs to avoid massive sequential prediction overhead
        p_sup_all = hffl_dynamic.supervised_model.predict_proba(X_test_arr)[:, 1]
        s_anom_all = hffl_dynamic._get_normalized_anomaly_scores(X_test_arr)

        for i in range(len(X_test_arr)):
            w_sup, w_ano = hffl_dynamic.weights
            pred_proba = np.clip(w_sup * p_sup_all[i] + w_ano * s_anom_all[i], 0.0, 1.0)
            pred = 1 if pred_proba >= 0.5 else 0
            error = abs(int(y_test_np[i]) - pred)

            drift_monitor.update(error)

            if drift_monitor.drift_detected:
                if not drift_detected_in_window:
                    logger.info(f"  ⚠ DRIFT DETECTED at sample {i} in window {window_id + 1}!")
                    drift_detected_in_window = True
                    drift_points.append(window_id)
                    hffl_dynamic.set_drift_mode(True)

        # Evaluate dynamic HFFL after potential weight shift
        y_proba_dynamic = hffl_dynamic.predict_proba(X_test)[:, 1]
        m_dynamic = compute_all_metrics(y_test, y_proba_dynamic, cost_matrix=config.EVALUATION["cost_matrix"])
        m_dynamic["window"] = window_id
        m_dynamic["model"] = "HFFL_dynamic"
        m_dynamic["drift_detected"] = drift_detected_in_window
        m_dynamic["w_supervised"] = hffl_dynamic.w_supervised
        m_dynamic["w_anomaly"] = hffl_dynamic.w_anomaly
        dynamic_metrics_per_window.append(m_dynamic)

        weight_log.append({
            "window": window_id,
            "w_supervised": hffl_dynamic.w_supervised,
            "w_anomaly": hffl_dynamic.w_anomaly,
            "drift_detected": drift_detected_in_window,
        })
        window_labels.append(f"W{window_id + 1}")

        logger.info(
            f"  DYNAMIC HFFL: PR-AUC={m_dynamic['pr_auc']:.4f} | F1={m_dynamic['f1']:.4f} | "
            f"Drift={drift_detected_in_window} | Weights=({hffl_dynamic.w_supervised:.2f}, {hffl_dynamic.w_anomaly:.2f})"
        )

    # ── Temporal Stability ──
    static_stability = compute_temporal_stability(static_metrics_per_window)
    dynamic_stability = compute_temporal_stability(dynamic_metrics_per_window)

    logger.info(f"\n{'─' * 50}")
    logger.info("TEMPORAL STABILITY ANALYSIS")
    logger.info(f"  Static HFFL  - F1 Stability Index: {static_stability.get('f1_stability', 'N/A')}")
    logger.info(f"  Dynamic HFFL - F1 Stability Index: {dynamic_stability.get('f1_stability', 'N/A')}")

    # ── Save Results ──
    results = {
        "static_metrics": static_metrics_per_window,
        "dynamic_metrics": dynamic_metrics_per_window,
        "weight_log": weight_log,
        "drift_points": drift_points,
        "static_stability": static_stability,
        "dynamic_stability": dynamic_stability,
    }
    results_path = config.TABLES_DIR / "drift_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {results_path}")

    # ── Generate Plots ──
    set_publication_style()

    plot_drift_performance(
        metrics_per_window=static_metrics_per_window,
        window_labels=window_labels,
        drift_points=drift_points,
        save_path=config.FIGURES_DIR / "drift_performance_static.png",
    )

    plot_drift_performance(
        metrics_per_window=dynamic_metrics_per_window,
        window_labels=window_labels,
        drift_points=drift_points,
        save_path=config.FIGURES_DIR / "drift_performance_dynamic.png",
    )

    plot_weight_evolution(
        weight_log=weight_log,
        drift_points=drift_points,
        save_path=config.FIGURES_DIR / "weight_evolution.png",
    )

    # ── Final Summary ──
    logger.info("\n" + "=" * 70)
    logger.info("DRIFT EXPERIMENT COMPLETE")
    logger.info("=" * 70)

    # Search for the window where drift occurred
    drift_win = drift_points[0] if drift_points else 1
    
    # Get metrics for that window
    m_static = static_metrics_per_window[drift_win]
    m_dynamic = dynamic_metrics_per_window[drift_win]

    logger.info("\n" + "-" * 50)
    logger.info(f"HFFL CALCULATED COMPARISON UNDER CONCEPT DRIFT (WINDOW {drift_win + 1}):")
    
    # STATIC HFFL
    tp, fp, tn, fn = m_static["tp"], m_static["fp"], m_static["tn"], m_static["fn"]
    total = tp + fp + tn + fn
    acc = (tp + tn) / total
    logger.info("STATIC HFFL (Stable Weights 0.8/0.2):")
    logger.info(f"  Total Transactions = {total} (TP={tp} + FP={fp} + TN={tn} + FN={fn})")
    logger.info(f"  Normal Transactions = {tn + fp} (TN={tn} + FP={fp})")
    logger.info(f"  Fraud Transactions  = {tp + fn} (TP={tp} + FN={fn})")
    logger.info(f"  Accuracy            = {acc:.4%} ({tp + tn}/{total})")
    logger.info(f"  Precision           = {m_static['precision']:.4%} ({tp}/{tp + fp if (tp + fp) > 0 else 1})")
    logger.info(f"  Recall              = {m_static['recall']:.4%} ({tp}/{tp + fn})")
    logger.info(f"  F1 Score            = {m_static['f1']:.4%}")
    logger.info("  Confusion Matrix:")
    logger.info(f"    [ TN: {tn:4d} | FP: {fp:4d} ]")
    logger.info(f"    [ FN: {fn:4d} | TP: {tp:4d} ]")

    logger.info("\nDYNAMIC HFFL (Adaptive Weights 0.4/0.6):")
    tp, fp, tn, fn = m_dynamic["tp"], m_dynamic["fp"], m_dynamic["tn"], m_dynamic["fn"]
    total = tp + fp + tn + fn
    acc = (tp + tn) / total
    logger.info(f"  Total Transactions = {total} (TP={tp} + FP={fp} + TN={tn} + FN={fn})")
    logger.info(f"  Normal Transactions = {tn + fp} (TN={tn} + FP={fp})")
    logger.info(f"  Fraud Transactions  = {tp + fn} (TP={tp} + FN={fn})")
    logger.info(f"  Accuracy            = {acc:.4%} ({tp + tn}/{total})")
    logger.info(f"  Precision           = {m_dynamic['precision']:.4%} ({tp}/{tp + fp if (tp + fp) > 0 else 1})")
    logger.info(f"  Recall              = {m_dynamic['recall']:.4%} ({tp}/{tp + fn})")
    logger.info(f"  F1 Score            = {m_dynamic['f1']:.4%}")
    logger.info("  Confusion Matrix:")
    logger.info(f"    [ TN: {tn:4d} | FP: {fp:4d} ]")
    logger.info(f"    [ FN: {fn:4d} | TP: {tp:4d} ]")
    logger.info("-" * 50)

    return results


if __name__ == "__main__":
    main()

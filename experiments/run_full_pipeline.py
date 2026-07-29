"""
Full Pipeline Orchestrator
===========================
Runs all experiments end-to-end on synthetic or real data and produces
a consolidated results summary with statistical validation.

Usage:
    python experiments/run_full_pipeline.py --use-synthetic --sample-size 5000
    python experiments/run_full_pipeline.py --dataset ieee_cis
"""

import sys
import argparse
import logging
import json
import time
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("full_pipeline")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the full fraud detection pipeline")
    parser.add_argument("--use-synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--sample-size", type=int, default=10000, help="Sample size for synthetic data")
    parser.add_argument("--dataset", type=str, default="ulb_european", choices=["ieee_cis", "ulb_european", "paysim", "creditcard"])
    parser.add_argument("--skip-baselines", action="store_true", help="Skip baseline experiments")
    parser.add_argument("--skip-explainability", action="store_true", help="Skip SHAP analysis")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of time-series CV folds")
    return parser.parse_args()


def run_phase(name: str, func, **kwargs) -> dict:
    """Run a pipeline phase with timing and error handling."""
    logger.info(f"\n{'█' * 70}")
    logger.info(f"PHASE: {name}")
    logger.info(f"{'█' * 70}")

    start = time.time()
    try:
        result = func(**kwargs)
        elapsed = time.time() - start
        logger.info(f"✓ {name} completed in {elapsed:.1f}s")
        return {"status": "success", "elapsed_seconds": round(elapsed, 1), "result": result}
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"✗ {name} FAILED after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "failed", "elapsed_seconds": round(elapsed, 1), "error": str(e)}


def main():
    args = parse_args()
    pipeline_start = time.time()

    logger.info("=" * 70)
    logger.info("  HYBRID FRAUD DETECTION FRAMEWORK - FULL PIPELINE")
    logger.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Mode: {'Synthetic' if args.use_synthetic else args.dataset}")
    logger.info("=" * 70)

    # Build common args for sub-experiments
    common_argv = []
    if args.use_synthetic:
        common_argv.extend(["--use-synthetic", "--sample-size", str(args.sample_size)])
    else:
        common_argv.extend(["--dataset", args.dataset])

    pipeline_results = {}

    # ──────────────────────────────────────────────────
    # PHASE 1: Baseline Supervised Models
    # ──────────────────────────────────────────────────
    if not args.skip_baselines:
        sys.argv = ["run_baselines.py"] + common_argv + ["--n-folds", str(args.n_folds)]
        from experiments.run_baselines import main as run_baselines_main
        pipeline_results["baselines"] = run_phase("Baseline Supervised Models", run_baselines_main)

    # ──────────────────────────────────────────────────
    # PHASE 2: HFFL Fusion
    # ──────────────────────────────────────────────────
    sys.argv = ["run_fusion.py"] + common_argv + ["--n-folds", str(args.n_folds), "--optimize-weights"]
    from experiments.run_fusion import main as run_fusion_main
    pipeline_results["fusion"] = run_phase("HFFL Fusion Layer", run_fusion_main)

    # ──────────────────────────────────────────────────
    # PHASE 3: Concept Drift with ADWIN
    # ──────────────────────────────────────────────────
    sys.argv = ["run_drift.py"] + common_argv + ["--n-windows", str(args.n_folds)]
    if args.use_synthetic:
        sys.argv.append("--inject-drift")
    from experiments.run_drift import main as run_drift_main
    pipeline_results["drift"] = run_phase("Concept Drift (ADWIN)", run_drift_main)

    # ──────────────────────────────────────────────────
    # PHASE 4: SHAP Explainability
    # ──────────────────────────────────────────────────
    if not args.skip_explainability:
        sys.argv = ["run_explainability.py"] + common_argv + [
            "--n-windows", "3", "--max-shap-samples", "2000"
        ]
        from experiments.run_explainability import main as run_explainability_main
        pipeline_results["explainability"] = run_phase("SHAP Explainability", run_explainability_main)

    # ──────────────────────────────────────────────────
    # PHASE 5: Statistical Validation
    # ──────────────────────────────────────────────────
    logger.info(f"\n{'█' * 70}")
    logger.info("PHASE: Statistical Validation")
    logger.info(f"{'█' * 70}")

    try:
        from src.evaluation.statistical import friedman_test, format_results_table
        import numpy as np

        # Load baseline and fusion results
        baseline_path = config.TABLES_DIR / "baseline_results.json"
        fusion_path = config.TABLES_DIR / "fusion_results.json"

        if baseline_path.exists() and fusion_path.exists():
            with open(baseline_path) as f:
                baseline_data = json.load(f)
            with open(fusion_path) as f:
                fusion_data = json.load(f)

            # Build results matrix for Friedman test
            model_names = list(set(r.get("model_name", r.get("model", "unknown")) for r in baseline_data + fusion_data))
            logger.info(f"  Models for comparison: {model_names}")

            # Extract PR-AUC per fold per model
            all_models_prauc = {}
            for r in baseline_data:
                key = f"{r.get('model_name', '')}_{r.get('balance_method', '')}"
                if key not in all_models_prauc:
                    all_models_prauc[key] = []
                all_models_prauc[key].append(r.get("pr_auc", 0))

            for r in fusion_data:
                key = r.get("model", "unknown")
                if key not in all_models_prauc:
                    all_models_prauc[key] = []
                all_models_prauc[key].append(r.get("pr_auc", 0))

            # Only include models with enough folds
            min_folds = min(len(v) for v in all_models_prauc.values()) if all_models_prauc else 0
            if min_folds >= 3:
                results_matrix = np.array([v[:min_folds] for v in all_models_prauc.values()])
                names = list(all_models_prauc.keys())
                stat, p_val = friedman_test(results_matrix)
                logger.info(f"  Friedman Test: statistic={stat:.4f}, p-value={p_val:.4f}")
                if p_val < config.EVALUATION["significance_level"]:
                    logger.info("  → Significant difference detected (p < 0.05)")
                else:
                    logger.info("  → No significant difference (p >= 0.05)")
            else:
                logger.warning(f"  Not enough folds for Friedman test (min_folds={min_folds})")

        pipeline_results["statistical"] = {"status": "success"}
    except Exception as e:
        logger.error(f"  Statistical validation failed: {e}")
        pipeline_results["statistical"] = {"status": "failed", "error": str(e)}

    # ──────────────────────────────────────────────────
    # FINAL SUMMARY
    # ──────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE COMPLETE")
    logger.info(f"  Total runtime: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    logger.info("=" * 70)

    for phase, result in pipeline_results.items():
        status = result.get("status", "unknown")
        elapsed = result.get("elapsed_seconds", "N/A")
        icon = "✓" if status == "success" else "✗"
        logger.info(f"  {icon} {phase:25s} | {status:8s} | {elapsed}s")

    logger.info(f"\n  Results directory: {config.RESULTS_DIR}")
    logger.info(f"  Figures directory: {config.FIGURES_DIR}")
    logger.info(f"  Tables directory:  {config.TABLES_DIR}")

    # Save pipeline summary
    summary_path = config.RESULTS_DIR / "pipeline_summary.json"
    summary = {
        "timestamp": datetime.now().isoformat(),
        "mode": "synthetic" if args.use_synthetic else args.dataset,
        "total_runtime_seconds": round(total_time, 1),
        "phases": {k: {"status": v.get("status"), "elapsed": v.get("elapsed_seconds")} for k, v in pipeline_results.items()},
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"  Summary saved to: {summary_path}")

    return pipeline_results


if __name__ == "__main__":
    main()

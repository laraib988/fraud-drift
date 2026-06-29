"""
Quick Pipeline Runner
======================
Runs all experiments with warnings suppressed and smaller parameters
for fast validation. Suppresses the sklearn parallel warnings that
flood stdout and slow down the pipeline.

Usage:
    python experiments/run_quick_pipeline.py
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import os
from pathlib import Path

# Suppress joblib verbose output
os.environ["PYTHONWARNINGS"] = "ignore"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Override n_jobs to 1 to avoid parallel overhead with small datasets
import config
config.N_JOBS = 1
# Patch all model params to use n_jobs=1
for model_name in config.MODEL_PARAMS:
    if "n_jobs" in config.MODEL_PARAMS[model_name]:
        config.MODEL_PARAMS[model_name]["n_jobs"] = 1

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("quick_pipeline")

def main():
    import time
    import json
    from datetime import datetime

    pipeline_start = time.time()
    logger.info("=" * 70)
    logger.info("  QUICK PIPELINE - Hybrid Fraud Detection Framework")
    logger.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    results = {}

    # ── PHASE 1: Baselines ──
    logger.info("\n" + "█" * 70)
    logger.info("PHASE 1: Baseline Supervised Models")
    logger.info("█" * 70)
    try:
        sys.argv = ["run_baselines.py", "--use-synthetic", "--sample-size", "3000", "--n-folds", "3"]
        from experiments.run_baselines import main as run_baselines
        baseline_results = run_baselines()
        results["baselines"] = {"status": "success", "n_results": len(baseline_results)}
        logger.info(f"✓ Baselines complete: {len(baseline_results)} results")
    except Exception as e:
        logger.error(f"✗ Baselines FAILED: {e}")
        import traceback; traceback.print_exc()
        results["baselines"] = {"status": "failed", "error": str(e)}

    # ── PHASE 2: Fusion ──
    logger.info("\n" + "█" * 70)
    logger.info("PHASE 2: HFFL Fusion Layer")
    logger.info("█" * 70)
    try:
        sys.argv = ["run_fusion.py", "--use-synthetic", "--sample-size", "3000", "--n-folds", "3", "--optimize-weights"]
        from experiments.run_fusion import main as run_fusion
        fusion_results = run_fusion()
        results["fusion"] = {"status": "success", "n_results": len(fusion_results)}
        logger.info(f"✓ Fusion complete: {len(fusion_results)} results")
    except Exception as e:
        logger.error(f"✗ Fusion FAILED: {e}")
        import traceback; traceback.print_exc()
        results["fusion"] = {"status": "failed", "error": str(e)}

    # ── PHASE 3: Drift ──
    logger.info("\n" + "█" * 70)
    logger.info("PHASE 3: Concept Drift (ADWIN)")
    logger.info("█" * 70)
    try:
        sys.argv = ["run_drift.py", "--use-synthetic", "--sample-size", "3000", "--n-windows", "3", "--inject-drift"]
        from experiments.run_drift import main as run_drift
        drift_results = run_drift()
        results["drift"] = {"status": "success"}
        logger.info("✓ Drift experiment complete")
    except Exception as e:
        logger.error(f"✗ Drift FAILED: {e}")
        import traceback; traceback.print_exc()
        results["drift"] = {"status": "failed", "error": str(e)}

    # ── PHASE 4: Explainability ──
    logger.info("\n" + "█" * 70)
    logger.info("PHASE 4: SHAP Explainability")
    logger.info("█" * 70)
    try:
        sys.argv = ["run_explainability.py", "--use-synthetic", "--sample-size", "3000",
                     "--n-windows", "3", "--max-shap-samples", "500"]
        from experiments.run_explainability import main as run_explainability
        explain_results = run_explainability()
        results["explainability"] = {"status": "success"}
        logger.info("✓ Explainability complete")
    except Exception as e:
        logger.error(f"✗ Explainability FAILED: {e}")
        import traceback; traceback.print_exc()
        results["explainability"] = {"status": "failed", "error": str(e)}

    # ── PHASE 5: Statistical Validation ──
    logger.info("\n" + "█" * 70)
    logger.info("PHASE 5: Statistical Validation")
    logger.info("█" * 70)
    try:
        from src.evaluation.statistical import friedman_test
        import numpy as np

        baseline_path = config.TABLES_DIR / "baseline_results.json"
        fusion_path = config.TABLES_DIR / "fusion_results.json"

        if baseline_path.exists() and fusion_path.exists():
            with open(baseline_path) as f:
                baseline_data = json.load(f)
            with open(fusion_path) as f:
                fusion_data = json.load(f)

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

            min_folds = min(len(v) for v in all_models_prauc.values()) if all_models_prauc else 0
            if min_folds >= 3:
                results_matrix = np.array([v[:min_folds] for v in all_models_prauc.values()])
                stat, p_val = friedman_test(results_matrix)
                logger.info(f"  Friedman Test: statistic={stat:.4f}, p-value={p_val:.4f}")
                if p_val < 0.05:
                    logger.info("  → Significant difference detected (p < 0.05)")
                else:
                    logger.info("  → No significant difference (p >= 0.05)")
            else:
                logger.warning(f"  Not enough folds for Friedman test (min_folds={min_folds})")
        results["statistical"] = {"status": "success"}
    except Exception as e:
        logger.error(f"  Statistical validation failed: {e}")
        results["statistical"] = {"status": "failed", "error": str(e)}

    # ── SUMMARY ──
    total_time = time.time() - pipeline_start
    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE COMPLETE")
    logger.info(f"  Total runtime: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    logger.info("=" * 70)

    for phase, result in results.items():
        status = result.get("status", "unknown")
        icon = "✓" if status == "success" else "✗"
        logger.info(f"  {icon} {phase:25s} | {status}")

    logger.info(f"\n  Results directory: {config.RESULTS_DIR}")
    logger.info(f"  Figures directory: {config.FIGURES_DIR}")
    logger.info(f"  Tables directory:  {config.TABLES_DIR}")

    # Save summary
    summary_path = config.RESULTS_DIR / "pipeline_summary.json"
    summary = {
        "timestamp": datetime.now().isoformat(),
        "mode": "synthetic",
        "total_runtime_seconds": round(total_time, 1),
        "phases": results,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"  Summary saved to: {summary_path}")

    return results


if __name__ == "__main__":
    main()

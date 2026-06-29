# Configuration for the Hybrid Fraud Detection Framework
# ======================================================
# Central configuration file for all experiment parameters,
# hyperparameters, file paths, and reproducibility settings.

import os
from pathlib import Path

# ──────────────────────────────────────────────────────────
# 1. PATHS
# ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"

# Create directories if they don't exist
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────
# 2. REPRODUCIBILITY
# ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
N_JOBS = -1  # Use all available CPU cores

# ──────────────────────────────────────────────────────────
# 3. DATASET CONFIGURATION
# ──────────────────────────────────────────────────────────
DATASETS = {
    "ieee_cis": {
        "name": "IEEE-CIS Fraud Detection",
        "raw_files": {
            "train_transaction": "train_transaction.csv",
            "train_identity": "train_identity.csv",
        },
        "kaggle_dataset": "ieee-fraud-detection",
        "n_samples": 590540,
        "fraud_rate": 0.035,
        "has_temporal": True,
        "temporal_column": "TransactionDT",
    },
    "ulb_european": {
        "name": "ULB European Credit Card Fraud",
        "raw_files": {
            "transactions": "creditcard.csv",
        },
        "kaggle_dataset": "mlg-ulb/creditcardfraud",
        "n_samples": 284807,
        "fraud_rate": 0.00173,
        "has_temporal": True,
        "temporal_column": "Time",
    },
    "paysim": {
        "name": "PaySim Mobile Money Fraud",
        "raw_files": {
            "transactions": "PS_20174392719_1491204439457_log.csv",
        },
        "kaggle_dataset": "ealaxi/paysim1",
        "n_samples": 6362620,
        "fraud_rate": 0.00129,
        "has_temporal": True,
        "temporal_column": "step",
    },
}

# ──────────────────────────────────────────────────────────
# 4. PREPROCESSING
# ──────────────────────────────────────────────────────────
PREPROCESSING = {
    "missing_threshold": 0.30,         # Drop features with >30% missing
    "impute_strategy": "median",       # Imputation method
    "scaler": "robust",                # RobustScaler (outlier-resistant)
    "feature_selection_method": "rfe", # Options: "rfe", "select_from_model"
    "feature_selection_threshold": "median",  # Keep features above median importance
    "feature_selection_n_estimators": 50,
    "max_features_to_keep": 150,       # Cap on total features after selection
}

# ──────────────────────────────────────────────────────────
# 5. CLASS IMBALANCE
# ──────────────────────────────────────────────────────────
IMBALANCE_METHODS = {
    "smote": {
        "sampling_strategy": 0.5,
        "k_neighbors": 5,
    },
    "adasyn": {
        "sampling_strategy": 0.5,
        "n_neighbors": 5,
    },
    "cost_sensitive": {
        "class_weight": "balanced",
    },
}

# ──────────────────────────────────────────────────────────
# 6. MODEL HYPERPARAMETERS
# ──────────────────────────────────────────────────────────
MODEL_PARAMS = {
    "RandomForest": {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "random_state": RANDOM_SEED,
        "n_jobs": N_JOBS,
    },
    "XGBoost": {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 100,
        "gamma": 1,
        "min_child_weight": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": N_JOBS,
        "eval_metric": "aucpr",
        "verbosity": 0,
    },
    "LightGBM": {
        "n_estimators": 300,
        "max_depth": -1,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "is_unbalance": True,
        "random_state": RANDOM_SEED,
        "n_jobs": N_JOBS,
        "verbose": -1,
    },
    "IsolationForest": {
        "n_estimators": 200,
        "max_samples": "auto",
        "contamination": 0.002,
        "max_features": 1.0,
        "random_state": RANDOM_SEED,
        "n_jobs": N_JOBS,
    },
    "LogisticRegression": {
        "C": 1.0,
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": RANDOM_SEED,
        "n_jobs": N_JOBS,
    },
}

# Cost-sensitive variants (overrides for class_weight / scale_pos_weight)
COST_SENSITIVE_OVERRIDES = {
    "RandomForest": {"class_weight": "balanced"},
    "XGBoost": {"scale_pos_weight": 200},
    "LightGBM": {"is_unbalance": True},
    "LogisticRegression": {"class_weight": "balanced"},
}

# ──────────────────────────────────────────────────────────
# 7. HYBRID FUSION LAYER (HFFL)
# ──────────────────────────────────────────────────────────
HFFL = {
    "stable_weights": (0.80, 0.20),     # (w_supervised, w_anomaly) under no drift
    "drift_weights": (0.40, 0.60),      # (w_supervised, w_anomaly) under drift
    "weight_optimization_grid": {
        "w_supervised": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    },
}

# ──────────────────────────────────────────────────────────
# 8. CONCEPT DRIFT
# ──────────────────────────────────────────────────────────
DRIFT = {
    "n_temporal_windows": 5,             # Number of walk-forward windows
    "adwin_delta": 0.002,                # ADWIN sensitivity parameter
    "min_window_size": 1000,             # Minimum samples per window
    "grace_period": 100,                 # Samples before ADWIN starts monitoring
}

# ──────────────────────────────────────────────────────────
# 9. EXPLAINABILITY (SHAP)
# ──────────────────────────────────────────────────────────
SHAP_CONFIG = {
    "max_samples_for_shap": 10000,       # Limit test samples for SHAP computation
    "background_samples": 100,           # Background dataset size for KernelExplainer
    "top_k_features": 15,                # Number of top features to display
    "plot_format": "png",
    "plot_dpi": 300,
}

# ──────────────────────────────────────────────────────────
# 10. EVALUATION
# ──────────────────────────────────────────────────────────
EVALUATION = {
    "fpr_thresholds": [0.001, 0.005, 0.01],   # FPR constraints: 0.1%, 0.5%, 1.0%
    "n_bootstrap": 1000,                       # Bootstrap iterations for CIs
    "bootstrap_ci_level": 0.95,                # 95% confidence intervals
    "significance_level": 0.05,                # Alpha for statistical tests
    "cost_matrix": {
        "cost_fp": 20,      # Cost of blocking a legitimate transaction ($)
        "cost_fn": 150,     # Cost of missing a fraud ($)
        "savings_tp": 100,  # Savings from catching a fraud ($)
    },
    "n_cv_folds": 5,         # Number of Time-Series CV folds
}

# ──────────────────────────────────────────────────────────
# 11. SYNTHETIC DATA (for testing without real datasets)
# ──────────────────────────────────────────────────────────
SYNTHETIC = {
    "n_samples": 50000,
    "n_features": 30,
    "fraud_rate": 0.02,
    "n_informative": 15,
    "n_temporal_windows": 5,
}

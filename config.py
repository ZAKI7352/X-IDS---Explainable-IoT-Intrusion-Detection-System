# =============================================================================
# config.py
# Project: Explainable IoT Intrusion Detection Using SHAP and LIME
# Author : Mohammad Zaki (B01816555)
# MSc Cyber Security — University of the West of Scotland
# =============================================================================

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
OUT_DIR    = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(OUT_DIR, "models")
PLOTS_DIR  = os.path.join(OUT_DIR, "plots")
METRICS_DIR= os.path.join(OUT_DIR, "metrics")
EXPL_DIR   = os.path.join(OUT_DIR, "explanations")
LOGS_DIR   = os.path.join(OUT_DIR, "logs")
REPORTS_DIR= os.path.join(BASE_DIR, "reports")

# ── Dataset ────────────────────────────────────────────────────────────────────
DATASET_PATH     = os.path.join(DATA_DIR, "gotham2025_synthetic.csv")
PROCESSED_PATH   = os.path.join(DATA_DIR, "gotham2025_processed.csv")
N_SAMPLES        = 50_000          # synthetic dataset size
RANDOM_SEED      = 42

# ── Train / Val / Test split ───────────────────────────────────────────────────
TRAIN_RATIO = 0.75
VAL_RATIO   = 0.10
TEST_RATIO  = 0.15

# ── Feature engineering ────────────────────────────────────────────────────────
TARGET_COLUMN   = "label"          # binary: 0=benign, 1=attack
ATTACK_LABEL    = 1
BENIGN_LABEL    = 0
TOP_K_FEATURES  = 15               # features to keep after selection

# ── Class imbalance ────────────────────────────────────────────────────────────
IMBALANCE_RATIO = 0.20             # ~20 % attack, 80 % benign
SMOTE_K         = 5                # k-neighbours for synthetic SMOTE

# ── Models ─────────────────────────────────────────────────────────────────────
MODELS = {
    "decision_tree": {
        "max_depth": 8,
        "min_samples_split": 20,
        "class_weight": "balanced",
    },
    "logistic_regression": {
        "C": 1.0,
        "max_iter": 1000,
        "class_weight": "balanced",
        "solver": "lbfgs",
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_split": 10,
        "class_weight": "balanced",
        "n_jobs": -1,
    },
    "gradient_boosting": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
    },
}

# ── SHAP / LIME ────────────────────────────────────────────────────────────────
N_LIME_SAMPLES      = 200          # neighbourhood samples for LIME surrogate
N_LIME_FEATURES     = 10           # top features in LIME explanation
N_SHAP_BACKGROUND   = 100          # background samples for SHAP
LIME_INSTANCES      = 5            # number of test instances to explain
TOP_K_AGREEMENT     = 10           # top-k for cross-explainer Jaccard
N_PERTURBATIONS     = 30           # perturbation stability runs

# ── Plot style ─────────────────────────────────────────────────────────────────
PLOT_DPI   = 150
PLOT_STYLE = "seaborn-v0_8-whitegrid"
PALETTE    = {
    "benign": "#2563EB",
    "attack": "#DC2626",
    "rf":     "#16A34A",
    "gb":     "#D97706",
    "dt":     "#7C3AED",
    "lr":     "#0891B2",
}

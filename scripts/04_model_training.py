# =============================================================================
# 04_model_training.py
# Train all four classifiers:
#   Tier 1 (Interpretable Baselines): Decision Tree, Logistic Regression
#   Tier 2 (Ensemble/Boosting):       Random Forest, Gradient Boosting
#
# Author : Mohammad Zaki (B01816555)
# Project: Explainable IoT IDS — MSc Cyber Security, UWS
# =============================================================================

import os
import sys
import json
import time
import warnings
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.tree          import DecisionTreeClassifier
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR,
    MODELS, RANDOM_SEED, PLOT_DPI, PLOT_STYLE, PALETTE
)

plt.style.use(PLOT_STYLE)


def load_data():
    """Load preprocessed splits."""
    d = {}
    # Scaled data (for LR)
    d["X_train"] = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    d["y_train"] = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    d["X_val"]   = np.load(os.path.join(DATA_DIR, "X_val.npy"))
    d["y_val"]   = np.load(os.path.join(DATA_DIR, "y_val.npy"))
    # Raw unscaled (for tree models)
    d["X_train_raw"] = np.load(os.path.join(DATA_DIR, "X_train_raw.npy"))
    d["y_train_raw"] = np.load(os.path.join(DATA_DIR, "y_train_raw.npy"))
    d["X_val_raw"]   = np.load(os.path.join(DATA_DIR, "X_val_raw.npy"))

    with open(os.path.join(DATA_DIR, "feature_meta.json")) as f:
        meta = json.load(f)
    d["feature_names"] = meta["selected_features"]
    return d


def build_models(cfg: dict):
    """Instantiate all four classifiers from config."""
    models = {
        "decision_tree": DecisionTreeClassifier(
            max_depth         = cfg["decision_tree"]["max_depth"],
            min_samples_split = cfg["decision_tree"]["min_samples_split"],
            class_weight      = cfg["decision_tree"]["class_weight"],
            random_state      = RANDOM_SEED,
        ),
        "logistic_regression": LogisticRegression(
            C            = cfg["logistic_regression"]["C"],
            max_iter     = cfg["logistic_regression"]["max_iter"],
            class_weight = cfg["logistic_regression"]["class_weight"],
            solver       = cfg["logistic_regression"]["solver"],
            random_state = RANDOM_SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators      = cfg["random_forest"]["n_estimators"],
            max_depth         = cfg["random_forest"]["max_depth"],
            min_samples_split = cfg["random_forest"]["min_samples_split"],
            class_weight      = cfg["random_forest"]["class_weight"],
            n_jobs            = cfg["random_forest"]["n_jobs"],
            random_state      = RANDOM_SEED,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators  = cfg["gradient_boosting"]["n_estimators"],
            learning_rate = cfg["gradient_boosting"]["learning_rate"],
            max_depth     = cfg["gradient_boosting"]["max_depth"],
            subsample     = cfg["gradient_boosting"]["subsample"],
            random_state  = RANDOM_SEED,
        ),
    }
    return models


def train_model(name: str, model, X_train, y_train, X_val, y_val):
    """Train one model, record timing, return fitted model + val score."""
    print(f"\n  Training: {name.replace('_',' ').title()}")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    val_acc = model.score(X_val, y_val)
    val_proba = model.predict_proba(X_val)[:, 1]

    print(f"    Train time : {train_time:.2f}s")
    print(f"    Val acc    : {val_acc*100:.2f}%")
    return model, train_time, val_acc


def plot_decision_tree_depth(dt_model):
    """Show DT depth vs accuracy curve (conceptual)."""
    # This is already set at max_depth=8 from config
    # Visualise feature importances from DT
    fig, ax = plt.subplots(figsize=(10, 5))
    importances = dt_model.feature_importances_

    with open(os.path.join(DATA_DIR, "feature_meta.json")) as f:
        meta = json.load(f)
    feat_names = meta["selected_features"]

    sorted_idx = np.argsort(importances)[::-1]
    colors = plt.cm.Purples(np.linspace(0.4, 0.9, len(feat_names)))[::-1]
    ax.bar(range(len(feat_names)),
           importances[sorted_idx], color=colors, edgecolor="white")
    ax.set_xticks(range(len(feat_names)))
    ax.set_xticklabels([feat_names[i] for i in sorted_idx],
                       rotation=45, ha="right", fontsize=9)
    ax.set_title("Decision Tree — Feature Importances (Gini)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Importance Score", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "08_dt_feature_importance.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_rf_feature_importances(rf_model, feature_names):
    """Random Forest feature importance plot."""
    importances = rf_model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(feature_names)))[::-1]
    ax.bar(range(len(feature_names)),
           importances[sorted_idx], color=colors, edgecolor="white")
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in sorted_idx],
                       rotation=45, ha="right", fontsize=9)
    ax.set_title("Random Forest — Feature Importances (Mean Decrease in Impurity)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Importance Score", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "09_rf_feature_importance.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_gb_feature_importances(gb_model, feature_names):
    """Gradient Boosting feature importance plot."""
    importances = gb_model.feature_importances_
    sorted_idx  = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Oranges(np.linspace(0.4, 0.9, len(feature_names)))[::-1]
    ax.bar(range(len(feature_names)),
           importances[sorted_idx], color=colors, edgecolor="white")
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in sorted_idx],
                       rotation=45, ha="right", fontsize=9)
    ax.set_title("Gradient Boosting — Feature Importances",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Importance Score", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "10_gb_feature_importance.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_training_times(timing: dict):
    """Bar chart of training times across models."""
    fig, ax = plt.subplots(figsize=(8, 4))
    names  = list(timing.keys())
    times  = list(timing.values())
    labels = [n.replace("_", "\n").title() for n in names]
    colors = [PALETTE["dt"], PALETTE["lr"], PALETTE["rf"], PALETTE["gb"]]

    bars = ax.bar(labels, times, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=1.5)
    ax.set_title("Model Training Time Comparison", fontsize=12, fontweight="bold")
    ax.set_ylabel("Training Time (seconds)", fontsize=10)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, t + 0.1,
                f"{t:.2f}s", ha="center", fontsize=9, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "11_training_times.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def run_training():
    print("=" * 60)
    print("[04] MODEL TRAINING")
    print("=" * 60)

    os.makedirs(MODELS_DIR, exist_ok=True)

    data         = load_data()
    feature_names= data["feature_names"]
    models       = build_models(MODELS)

    # Use raw (unscaled) for tree models, scaled for LR
    tree_models  = ["decision_tree", "random_forest", "gradient_boosting"]
    linear_models= ["logistic_regression"]

    timing     = {}
    val_scores = {}

    for name, model in models.items():
        if name in tree_models:
            X_tr = data["X_train_raw"]
            y_tr = data["y_train_raw"]
            X_v  = data["X_val_raw"]
            y_v  = data["y_val"]
        else:
            X_tr = data["X_train"]
            y_tr = data["y_train"]
            X_v  = data["X_val"]
            y_v  = data["y_val"]

        model, t, val_acc = train_model(name, model, X_tr, y_tr, X_v, y_v)
        timing[name]     = round(t, 3)
        val_scores[name] = round(val_acc, 4)

        # Save model
        model_path = os.path.join(MODELS_DIR, f"{name}.pkl")
        joblib.dump(model, model_path)
        print(f"    Saved: {model_path}")

    # Feature importance plots
    dt = joblib.load(os.path.join(MODELS_DIR, "decision_tree.pkl"))
    rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.pkl"))
    gb = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.pkl"))

    plot_decision_tree_depth(dt)
    plot_rf_feature_importances(rf, feature_names)
    plot_gb_feature_importances(gb, feature_names)
    plot_training_times(timing)

    # Save training summary
    summary = {"training_times": timing, "val_accuracy": val_scores}
    with open(os.path.join(METRICS_DIR, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Training Summary:")
    print(f"  {'Model':<25} {'Time':>8}  {'Val Acc':>10}")
    print(f"  {'-'*47}")
    for name in models:
        print(f"  {name:<25} {timing[name]:>7.2f}s  {val_scores[name]*100:>9.2f}%")

    print(f"\n[04] Training complete ✓")
    return models, timing, val_scores


if __name__ == "__main__":
    run_training()

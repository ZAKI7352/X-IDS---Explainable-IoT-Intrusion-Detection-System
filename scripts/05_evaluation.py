# =============================================================================
# 05_evaluation.py
# Comprehensive performance evaluation of all trained models:
#   Accuracy, Precision, Recall, F1, ROC-AUC, FPR, FNR
#   Confusion matrices, ROC curves, Precision-Recall curves
#
# Author : Mohammad Zaki (B01816555)
# Project: Explainable IoT IDS — MSc Cyber Security, UWS
# =============================================================================

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score, classification_report
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR,
    PLOT_DPI, PLOT_STYLE, PALETTE
)

plt.style.use(PLOT_STYLE)

MODEL_NAMES  = ["decision_tree", "logistic_regression", "random_forest", "gradient_boosting"]
MODEL_LABELS = ["Decision Tree", "Logistic Regression", "Random Forest", "Gradient Boosting"]
MODEL_COLORS = [PALETTE["dt"], PALETTE["lr"], PALETTE["rf"], PALETTE["gb"]]


def load_test_data():
    X_test     = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test     = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    X_test_raw = np.load(os.path.join(DATA_DIR, "X_test_raw.npy"))

    with open(os.path.join(DATA_DIR, "feature_meta.json")) as f:
        meta = json.load(f)
    return X_test, X_test_raw, y_test, meta["selected_features"]


def compute_metrics(y_true, y_pred, y_proba, model_name):
    """Compute full set of cybersecurity-relevant metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr_val = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    metrics = {
        "model"      : model_name,
        "accuracy"   : round(accuracy_score(y_true, y_pred), 4),
        "precision"  : round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall"     : round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score"   : round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc"    : round(roc_auc_score(y_true, y_proba), 4),
        "fpr"        : round(fpr_val, 4),
        "fnr"        : round(fnr_val, 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    return metrics


def plot_confusion_matrices(all_results: dict, y_test: np.ndarray, predictions: dict):
    """2x2 grid of confusion matrices for all models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, (name, label) in enumerate(zip(MODEL_NAMES, MODEL_LABELS)):
        if name not in predictions:
            continue
        y_pred = predictions[name]
        cm     = confusion_matrix(y_test, y_pred)
        im     = axes[i].imshow(cm, interpolation="nearest",
                                cmap=plt.cm.Blues, aspect="auto")
        axes[i].set_title(f"{label}", fontsize=12, fontweight="bold", pad=10)

        classes = ["Benign", "Attack"]
        tick_marks = np.arange(2)
        axes[i].set_xticks(tick_marks)
        axes[i].set_xticklabels(classes, fontsize=10)
        axes[i].set_yticks(tick_marks)
        axes[i].set_yticklabels(classes, fontsize=10)
        axes[i].set_ylabel("True Label", fontsize=10)
        axes[i].set_xlabel("Predicted Label", fontsize=10)

        thresh = cm.max() / 2.0
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                axes[i].text(col, row, f"{cm[row, col]:,}",
                             ha="center", va="center", fontsize=13,
                             fontweight="bold",
                             color="white" if cm[row, col] > thresh else "black")
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    plt.suptitle("Confusion Matrices — All Models (Test Set)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "12_confusion_matrices.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_roc_curves(y_test: np.ndarray, probas: dict):
    """ROC curves for all models on a single plot."""
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Baseline (AUC=0.50)")

    for name, label, color in zip(MODEL_NAMES, MODEL_LABELS, MODEL_COLORS):
        if name not in probas:
            continue
        fpr_arr, tpr_arr, _ = roc_curve(y_test, probas[name])
        auc = roc_auc_score(y_test, probas[name])
        ax.plot(fpr_arr, tpr_arr, lw=2, color=color,
                label=f"{label}  (AUC = {auc:.4f})")

    ax.set_xlabel("False Positive Rate (FPR)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curves — All Models (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "13_roc_curves.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_precision_recall_curves(y_test: np.ndarray, probas: dict):
    """Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(8, 7))

    for name, label, color in zip(MODEL_NAMES, MODEL_LABELS, MODEL_COLORS):
        if name not in probas:
            continue
        prec, rec, _ = precision_recall_curve(y_test, probas[name])
        ap = average_precision_score(y_test, probas[name])
        ax.plot(rec, prec, lw=2, color=color,
                label=f"{label}  (AP = {ap:.4f})")

    base = y_test.sum() / len(y_test)
    ax.axhline(y=base, color="gray", linestyle="--", lw=1.5,
               label=f"Baseline (AP={base:.3f})")
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves — All Models (Test Set)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.02])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "14_pr_curves.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_metrics_comparison(metrics_list: list):
    """Grouped bar chart comparing all metrics across models."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    x = np.arange(len(metric_labels))
    width = 0.18
    offsets = np.linspace(-width*1.5, width*1.5, 4)

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, (m, color, label) in enumerate(
            zip(metrics_list, MODEL_COLORS, MODEL_LABELS)):
        vals = [m[k] for k in metric_keys]
        ax.bar(x + offsets[i], vals, width, label=label,
               color=color, alpha=0.85, edgecolor="white", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0.5, 1.03)
    ax.set_title("Performance Metrics Comparison — All Models (Test Set)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "15_metrics_comparison.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_fpr_fnr(metrics_list: list):
    """FPR and FNR comparison — critical operational metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = [m["model"].replace("_", "\n").title() for m in metrics_list]
    colors = MODEL_COLORS

    for ax, key, title, ylabel in zip(
        axes,
        ["fpr", "fnr"],
        ["False Positive Rate (FPR)\n— False Alarm Rate",
         "False Negative Rate (FNR)\n— Missed Attack Rate"],
        ["FPR (lower is better)", "FNR (lower is better)"]
    ):
        vals = [m[key] for m in metrics_list]
        bars = ax.bar(names, vals, color=colors, alpha=0.85,
                      edgecolor="white", linewidth=1.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.002,
                    f"{v*100:.2f}%", ha="center", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.25 + 0.01)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Operational Error Rates — FPR and FNR by Model",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "16_fpr_fnr.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def print_metrics_table(metrics_list: list):
    """Print a formatted metrics table to console."""
    print(f"\n  {'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} "
          f"{'F1':>7} {'AUC':>7} {'FPR':>7} {'FNR':>7}")
    print(f"  {'-'*73}")
    for m in metrics_list:
        print(f"  {m['model']:<25} "
              f"{m['accuracy']*100:>6.2f}% "
              f"{m['precision']*100:>6.2f}% "
              f"{m['recall']*100:>6.2f}% "
              f"{m['f1_score']*100:>6.2f}% "
              f"{m['roc_auc']*100:>6.2f}% "
              f"{m['fpr']*100:>6.2f}% "
              f"{m['fnr']*100:>6.2f}%")


def run_evaluation():
    print("=" * 60)
    print("[05] MODEL EVALUATION")
    print("=" * 60)

    X_test, X_test_raw, y_test, feature_names = load_test_data()
    tree_models   = {"decision_tree", "random_forest", "gradient_boosting"}

    metrics_list = []
    predictions  = {}
    probas       = {}

    for name, label in zip(MODEL_NAMES, MODEL_LABELS):
        model_path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if not os.path.exists(model_path):
            print(f"  [SKIP] {name} — model file not found")
            continue

        model   = joblib.load(model_path)
        X_input = X_test_raw if name in tree_models else X_test
        y_pred  = model.predict(X_input)
        y_proba = model.predict_proba(X_input)[:, 1]

        m = compute_metrics(y_test, y_pred, y_proba, name)
        metrics_list.append(m)
        predictions[name] = y_pred
        probas[name]      = y_proba

        print(f"\n  {label}:")
        print(f"    Accuracy : {m['accuracy']*100:.2f}%")
        print(f"    F1-Score : {m['f1_score']*100:.2f}%")
        print(f"    ROC-AUC  : {m['roc_auc']*100:.2f}%")
        print(f"    FPR      : {m['fpr']*100:.2f}%   FNR: {m['fnr']*100:.2f}%")

        # Detailed classification report
        print(f"\n    Classification Report:")
        report = classification_report(y_test, y_pred,
                                       target_names=["Benign", "Attack"],
                                       digits=4)
        for line in report.split("\n"):
            print(f"      {line}")

    print_metrics_table(metrics_list)

    # Generate all evaluation plots
    print("\n  Generating evaluation plots...")
    plot_confusion_matrices({}, y_test, predictions)
    plot_roc_curves(y_test, probas)
    plot_precision_recall_curves(y_test, probas)
    plot_metrics_comparison(metrics_list)
    plot_fpr_fnr(metrics_list)

    # Save results
    results_path = os.path.join(METRICS_DIR, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(metrics_list, f, indent=2)
    print(f"\n  Results saved : {results_path}")

    # Save as CSV table too
    df_results = pd.DataFrame(metrics_list)
    csv_path   = os.path.join(METRICS_DIR, "evaluation_results.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"  CSV saved     : {csv_path}")

    # Identify best model (by F1)
    best = max(metrics_list, key=lambda x: x["f1_score"])
    print(f"\n  Best model (F1): {best['model']} — F1={best['f1_score']*100:.2f}%")

    with open(os.path.join(METRICS_DIR, "best_model.json"), "w") as f:
        json.dump({"best_model": best["model"], "metrics": best}, f, indent=2)

    print(f"\n[05] Evaluation complete ✓")
    return metrics_list, best["model"]


if __name__ == "__main__":
    run_evaluation()

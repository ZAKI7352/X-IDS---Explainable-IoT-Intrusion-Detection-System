# =============================================================================
# 09_tradeoff_analysis.py
# Detectivity-Efficiency-Explainability Trilemma Analysis.
# Synthesises all results into a structured trade-off report with
# radar charts, scatter plots, and a deployment recommendation.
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
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, MODELS_DIR, PLOTS_DIR, EXPL_DIR, METRICS_DIR, REPORTS_DIR,
    PLOT_DPI, PLOT_STYLE, PALETTE
)

plt.style.use(PLOT_STYLE)
os.makedirs(REPORTS_DIR, exist_ok=True)

MODEL_NAMES  = ["decision_tree", "logistic_regression",
                "random_forest", "gradient_boosting"]
MODEL_LABELS = ["Decision\nTree", "Logistic\nRegression",
                "Random\nForest", "Gradient\nBoosting"]
MODEL_COLORS = [PALETTE["dt"], PALETTE["lr"], PALETTE["rf"], PALETTE["gb"]]


def measure_inference_latency(model, X: np.ndarray,
                               n_repeats: int = 5) -> float:
    """Measure mean inference latency in milliseconds."""
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        model.predict_proba(X)
        times.append(time.perf_counter() - t0)
    return round(float(np.mean(times)) * 1000, 3)  # ms


def measure_explanation_overhead(model, X_sample: np.ndarray,
                                  X_bg: np.ndarray,
                                  n_feat: int,
                                  n_lime_samples: int = 200) -> dict:
    """
    Measure time to generate one LIME explanation.
    Returns overhead in milliseconds.
    """
    from sklearn.linear_model import Ridge

    rng  = np.random.default_rng(42)
    stds = X_bg.std(axis=0) + 1e-8
    inst = X_sample[0]

    t0 = time.perf_counter()
    for _ in range(5):
        Z = rng.normal(loc=inst, scale=stds * 0.2,
                       size=(n_lime_samples, n_feat))
        bb_preds = model.predict_proba(Z)[:, 1]
        diffs    = (Z - inst) / (stds + 1e-8)
        dists    = np.sqrt((diffs ** 2).sum(axis=1))
        weights  = np.exp(-(dists ** 2) / 0.75 ** 2)
        s = Ridge(alpha=1.0, fit_intercept=True)
        s.fit(Z, bb_preds, sample_weight=weights)
    lime_ms = (time.perf_counter() - t0) / 5 * 1000

    return {"lime_ms": round(lime_ms, 2)}


def load_all_results():
    """Load all saved metrics from previous scripts."""
    results = {}

    eval_path = os.path.join(METRICS_DIR, "evaluation_results.json")
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            results["evaluation"] = {r["model"]: r for r in json.load(f)}

    xai_path = os.path.join(METRICS_DIR, "xai_quality_metrics.json")
    if os.path.exists(xai_path):
        with open(xai_path) as f:
            results["xai"] = json.load(f)

    train_path = os.path.join(METRICS_DIR, "training_summary.json")
    if os.path.exists(train_path):
        with open(train_path) as f:
            results["training"] = json.load(f)

    return results


def plot_radar_chart(scores: dict):
    """
    Radar chart showing the three dimensions:
    Detection Performance, Computational Efficiency, Explainability Quality
    """
    categories = ["Detection\n(F1)", "Low FPR\n(1-FPR)", "Efficiency\n(1-latency_norm)",
                  "Fidelity", "Stability", "Agreement\n(Jaccard)"]
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Close the loop

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for model_name, label, color in zip(
        ["random_forest", "gradient_boosting", "decision_tree", "logistic_regression"],
        ["Random Forest", "Gradient Boosting", "Decision Tree", "Logistic Regression"],
        [PALETTE["rf"], PALETTE["gb"], PALETTE["dt"], PALETTE["lr"]]
    ):
        if model_name not in scores:
            continue
        s = scores[model_name]
        vals = [
            s.get("f1",         0.5),
            s.get("low_fpr",    0.5),
            s.get("efficiency", 0.5),
            s.get("fidelity",   0.5),
            s.get("stability",  0.5),
            s.get("jaccard",    0.5),
        ]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2, color=color, label=label, markersize=5)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=7, color="grey")
    ax.spines["polar"].set_visible(False)
    ax.set_title("Detectivity-Efficiency-Explainability\nTrilemma — Radar Chart",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "26_trilemma_radar.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_scatter_tradeoff(scores: dict):
    """Scatter plot: Detection (F1) vs Explanation Quality (fidelity)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    model_order = ["decision_tree", "logistic_regression",
                   "random_forest", "gradient_boosting"]
    labels      = ["Decision Tree", "Logistic Regression",
                   "Random Forest", "Gradient Boosting"]
    colors      = [PALETTE["dt"], PALETTE["lr"], PALETTE["rf"], PALETTE["gb"]]

    # Panel 1: F1 vs Fidelity
    ax = axes[0]
    for mn, lbl, col in zip(model_order, labels, colors):
        if mn not in scores:
            continue
        x = scores[mn].get("fidelity",  0.5)
        y = scores[mn].get("f1",        0.5)
        ax.scatter(x, y, color=col, s=200, zorder=5, edgecolors="white", lw=1.5)
        ax.annotate(lbl, (x, y), textcoords="offset points",
                    xytext=(8, 5), fontsize=9, color=col, fontweight="bold")
    ax.set_xlabel("Explanation Fidelity (R²)", fontsize=11)
    ax.set_ylabel("Detection F1-Score", fontsize=11)
    ax.set_title("Detection Performance vs Explanation Fidelity",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Efficiency vs Stability
    ax = axes[1]
    for mn, lbl, col in zip(model_order, labels, colors):
        if mn not in scores:
            continue
        x = scores[mn].get("efficiency", 0.5)
        y = scores[mn].get("stability",  0.5)
        ax.scatter(x, y, color=col, s=200, zorder=5, edgecolors="white", lw=1.5)
        ax.annotate(lbl, (x, y), textcoords="offset points",
                    xytext=(8, 5), fontsize=9, color=col, fontweight="bold")
    ax.set_xlabel("Computational Efficiency (normalised, higher=faster)", fontsize=11)
    ax.set_ylabel("Explanation Stability (Spearman ρ)", fontsize=11)
    ax.set_title("Computational Efficiency vs Explanation Stability",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.suptitle("Trade-off Analysis — Detectivity-Efficiency-Explainability Trilemma",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "27_tradeoff_scatter.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_comprehensive_summary(all_data: pd.DataFrame):
    """Heatmap-style summary table of all metrics."""
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axis("off")

    cols = ["F1-Score", "ROC-AUC", "FPR", "FNR",
            "Train Time", "Inf. Latency", "Fidelity", "Stability", "Jaccard@10"]
    rows = all_data["model"].tolist()

    cell_data = []
    for _, row in all_data.iterrows():
        cell_data.append([
            f"{row.get('f1_score',0)*100:.2f}%",
            f"{row.get('roc_auc',0)*100:.2f}%",
            f"{row.get('fpr',0)*100:.2f}%",
            f"{row.get('fnr',0)*100:.2f}%",
            f"{row.get('train_time',0):.2f}s",
            f"{row.get('inference_ms',0):.1f}ms",
            f"{row.get('fidelity',0):.3f}",
            f"{row.get('stability',0):.3f}",
            f"{row.get('jaccard_k10',0):.2f}",
        ])

    table = ax.table(
        cellText    = cell_data,
        colLabels   = cols,
        rowLabels   = [r.replace("_", " ").title() for r in rows],
        cellLoc     = "center",
        loc         = "center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.3, 2.0)

    # Header styling
    for j in range(len(cols)):
        table[0, j].set_facecolor("#1F3864")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Row label styling
    for i in range(1, len(rows)+1):
        table[i, -1].set_facecolor("#EEF2FF")
        # Highlight best values
        for j, col_key in enumerate(["f1_score","roc_auc"]):
            pass  # highlight best model rows

    ax.set_title("Comprehensive Results Summary — All Models",
                 fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "28_comprehensive_summary_table.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def run_tradeoff_analysis():
    print("=" * 60)
    print("[09] TRADE-OFF ANALYSIS")
    print("=" * 60)

    results  = load_all_results()
    X_test   = np.load(os.path.join(DATA_DIR, "X_test_raw.npy"))
    X_bg     = X_test[:100]
    n_feat   = X_test.shape[1]

    # ── Measure inference latency ──────────────────────────────────
    print("\n  Measuring inference latency...")
    latency = {}
    expl_overhead = {}
    tree_models = {"decision_tree", "random_forest", "gradient_boosting"}

    for name in MODEL_NAMES:
        mp = os.path.join(MODELS_DIR, f"{name}.pkl")
        if not os.path.exists(mp):
            continue
        model = joblib.load(mp)
        lat = measure_inference_latency(model, X_test[:1000], n_repeats=5)
        latency[name] = lat
        print(f"    {name:<25}: {lat:.2f} ms")

        if name in {"random_forest", "gradient_boosting"}:
            overhead = measure_explanation_overhead(model, X_test[:5], X_bg, n_feat)
            expl_overhead[name] = overhead
            print(f"    {name:<25}: LIME overhead = {overhead['lime_ms']:.2f} ms/instance")

    # ── Compile normalised scores for radar ───────────────────────
    eval_data = results.get("evaluation", {})
    xai_data  = results.get("xai", {})
    train_data= results.get("training", {})

    max_lat = max(latency.values()) if latency else 1

    scores = {}
    for name in MODEL_NAMES:
        ev = eval_data.get(name, {})
        xai_summary = xai_data.get("summary", {}).get(name, {})
        scores[name] = {
            "f1":         ev.get("f1_score", 0.0),
            "low_fpr":    1 - ev.get("fpr", 1.0),
            "efficiency": 1 - (latency.get(name, max_lat) / (max_lat + 1e-9)),
            "fidelity":   float(xai_summary.get("fidelity",  0.0) or 0.0),
            "stability":  float(xai_summary.get("stability", 0.0) or 0.0),
            "jaccard":    float(xai_summary.get("jaccard_k10", 0.0) or 0.0),
        }

    # ── Build comprehensive dataframe ─────────────────────────────
    rows = []
    for name in MODEL_NAMES:
        ev = eval_data.get(name, {})
        xai_s = xai_data.get("summary", {}).get(name, {})
        tt    = train_data.get("training_times", {}).get(name, 0)
        row   = {
            "model":         name,
            "f1_score":      ev.get("f1_score", 0),
            "roc_auc":       ev.get("roc_auc",  0),
            "fpr":           ev.get("fpr",       0),
            "fnr":           ev.get("fnr",       0),
            "train_time":    tt,
            "inference_ms":  latency.get(name, 0),
            "fidelity":      float(xai_s.get("fidelity",    0) or 0),
            "stability":     float(xai_s.get("stability",   0) or 0),
            "jaccard_k10":   float(xai_s.get("jaccard_k10", 0) or 0),
        }
        rows.append(row)

    df_summary = pd.DataFrame(rows)

    # ── Plots ─────────────────────────────────────────────────────
    print("\n  Generating trade-off plots...")
    plot_radar_chart(scores)
    plot_scatter_tradeoff(scores)
    plot_comprehensive_summary(df_summary)

    # ── Deployment recommendation ──────────────────────────────────
    # Score each model across all 3 dimensions (weighted)
    recommendations = {}
    for name in MODEL_NAMES:
        s = scores.get(name, {})
        # Weighted composite:  detection 40%, efficiency 30%, explainability 30%
        det_score  = (s.get("f1", 0) + s.get("low_fpr", 0)) / 2
        eff_score  = s.get("efficiency", 0)
        expl_score = (s.get("fidelity", 0) + s.get("stability", 0) + s.get("jaccard", 0)) / 3
        composite  = 0.40 * det_score + 0.30 * eff_score + 0.30 * expl_score
        recommendations[name] = {
            "detection_score":      round(det_score, 4),
            "efficiency_score":     round(eff_score, 4),
            "explainability_score": round(expl_score, 4),
            "composite_score":      round(composite, 4),
        }

    best = max(recommendations.items(), key=lambda x: x[1]["composite_score"])
    print(f"\n  Deployment Recommendation: {best[0].replace('_',' ').title()}")
    print(f"  Composite score: {best[1]['composite_score']:.4f}")

    # ── Save everything ───────────────────────────────────────────
    final_report = {
        "latency_ms":        latency,
        "explanation_overhead_ms": expl_overhead,
        "normalised_scores": scores,
        "composite_scores":  recommendations,
        "best_deployment_model": best[0],
        "summary_table":     df_summary.to_dict(orient="records"),
    }
    path = os.path.join(METRICS_DIR, "tradeoff_analysis.json")
    with open(path, "w") as f:
        json.dump(final_report, f, indent=2, default=str)
    print(f"\n  Trade-off report saved: {path}")

    df_summary.to_csv(
        os.path.join(REPORTS_DIR, "final_results_summary.csv"), index=False
    )
    print(f"  CSV summary saved: {REPORTS_DIR}/final_results_summary.csv")

    # Print final table
    print(f"\n  Final Trade-off Summary:")
    print(f"  {'Model':<25} {'Composite':>10} {'Detection':>10} "
          f"{'Efficiency':>12} {'Explainability':>15}")
    print(f"  {'-'*75}")
    for name, rec in recommendations.items():
        print(f"  {name:<25} "
              f"{rec['composite_score']:>10.4f} "
              f"{rec['detection_score']:>10.4f} "
              f"{rec['efficiency_score']:>12.4f} "
              f"{rec['explainability_score']:>15.4f}")

    print(f"\n[09] Trade-off Analysis complete ✓")
    return final_report


if __name__ == "__main__":
    run_tradeoff_analysis()

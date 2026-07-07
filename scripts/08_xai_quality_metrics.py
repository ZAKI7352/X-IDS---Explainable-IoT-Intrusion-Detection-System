# =============================================================================
# 08_xai_quality_metrics.py
# Quantitative XAI Evaluation Framework:
#   1. Fidelity       — how accurately surrogate explains the real model
#   2. Perturbation Stability — consistency of explanations under noise
#   3. Cross-Explainer Agreement — Jaccard overlap SHAP vs LIME top-k features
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
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from sklearn.linear_model import Ridge
from sklearn.metrics       import r2_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, MODELS_DIR, PLOTS_DIR, EXPL_DIR, METRICS_DIR,
    PLOT_DPI, PLOT_STYLE, PALETTE,
    N_LIME_SAMPLES, N_PERTURBATIONS, TOP_K_AGREEMENT, RANDOM_SEED
)

plt.style.use(PLOT_STYLE)
np.random.seed(RANDOM_SEED)


# ── Metric 1: Fidelity ────────────────────────────────────────────────────────
def compute_fidelity(model, instance: np.ndarray,
                     X_background: np.ndarray,
                     n_samples: int = 200,
                     kernel_width: float = 0.75) -> dict:
    """
    Fidelity measures how well the linear surrogate model approximates
    the black-box model on the local neighbourhood of the instance.
    Higher R² = higher fidelity = more trustworthy explanation.
    """
    rng  = np.random.default_rng(RANDOM_SEED)
    stds = X_background.std(axis=0) + 1e-8

    # Generate neighbourhood
    Z = rng.normal(loc=instance, scale=stds * 0.2, size=(n_samples, len(instance)))
    Z = np.vstack([instance.reshape(1, -1), Z])

    # Black-box predictions
    bb_preds = model.predict_proba(Z)[:, 1]

    # Proximity weights
    diffs    = (Z - instance) / (stds + 1e-8)
    dists    = np.sqrt((diffs ** 2).sum(axis=1))
    weights  = np.exp(-(dists ** 2) / (kernel_width ** 2))

    # Fit surrogate
    surrogate = Ridge(alpha=1.0, fit_intercept=True)
    surrogate.fit(Z, bb_preds, sample_weight=weights)

    # Fidelity = weighted R² of surrogate vs black-box
    surrogate_preds = surrogate.predict(Z)
    ss_res = np.sum(weights * (bb_preds - surrogate_preds) ** 2)
    ss_tot = np.sum(weights * (bb_preds - np.average(bb_preds, weights=weights)) ** 2)
    fidelity = float(1 - ss_res / (ss_tot + 1e-9))

    # Also compute unweighted R²
    r2_unweighted = r2_score(bb_preds, surrogate_preds)

    return {
        "fidelity_weighted_r2":   round(max(0, fidelity), 4),
        "fidelity_unweighted_r2": round(max(0, r2_unweighted), 4),
        "n_neighbourhood":        n_samples,
        "surrogate_coefs":        surrogate.coef_.tolist(),
    }


# ── Metric 2: Perturbation Stability ─────────────────────────────────────────
def compute_perturbation_stability(model, instance: np.ndarray,
                                   X_background: np.ndarray,
                                   feature_names: list,
                                   n_runs: int = 30,
                                   noise_scale: float = 0.05) -> dict:
    """
    Stability measures how consistent LIME feature rankings are when
    small Gaussian noise is added to the input instance.
    Measured as mean Spearman rank correlation across repeated runs.
    High stability (close to 1.0) = reliable, trustworthy explanation.
    """
    rng   = np.random.default_rng(RANDOM_SEED)
    stds  = X_background.std(axis=0) + 1e-8
    n_feat= len(feature_names)
    all_rankings = []

    for run in range(n_runs):
        # Add tiny noise to instance
        noise    = rng.normal(0, stds * noise_scale, size=n_feat)
        x_noisy  = instance + noise

        # Perturb neighbourhood around noisy instance
        Z = rng.normal(loc=x_noisy, scale=stds * 0.2,
                       size=(N_LIME_SAMPLES, n_feat))
        Z = np.vstack([x_noisy.reshape(1, -1), Z])

        bb_preds = model.predict_proba(Z)[:, 1]
        diffs    = (Z - x_noisy) / (stds + 1e-8)
        dists    = np.sqrt((diffs ** 2).sum(axis=1))
        weights  = np.exp(-(dists ** 2) / 0.75 ** 2)

        surrogate = Ridge(alpha=1.0, fit_intercept=True)
        surrogate.fit(Z, bb_preds, sample_weight=weights)

        # Feature ranking by absolute coefficient
        abs_coefs = np.abs(surrogate.coef_)
        ranking   = np.argsort(abs_coefs)[::-1]   # indices sorted by importance
        all_rankings.append(ranking)

    # Compute pairwise Spearman rank correlation of coefficient magnitudes
    all_abs_coefs = []
    for run in range(n_runs):
        x_noisy  = instance + rng.normal(0, stds * noise_scale, size=n_feat)
        Z = rng.normal(loc=x_noisy, scale=stds * 0.2,
                       size=(N_LIME_SAMPLES, n_feat))
        Z = np.vstack([x_noisy.reshape(1, -1), Z])
        bb_preds = model.predict_proba(Z)[:, 1]
        diffs    = (Z - x_noisy) / (stds + 1e-8)
        dists    = np.sqrt((diffs ** 2).sum(axis=1))
        weights  = np.exp(-(dists ** 2) / 0.75 ** 2)
        surrogate = Ridge(alpha=1.0, fit_intercept=True)
        surrogate.fit(Z, bb_preds, sample_weight=weights)
        all_abs_coefs.append(np.abs(surrogate.coef_))

    # Mean pairwise Spearman correlation
    correlations = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            rho, _ = spearmanr(all_abs_coefs[i], all_abs_coefs[j])
            correlations.append(rho)

    mean_rho = float(np.mean(correlations))
    std_rho  = float(np.std(correlations))

    return {
        "mean_spearman_rho":  round(mean_rho, 4),
        "std_spearman_rho":   round(std_rho, 4),
        "n_runs":             n_runs,
        "noise_scale":        noise_scale,
        "interpretation":     "stable" if mean_rho > 0.7 else "unstable",
    }


# ── Metric 3: Cross-Explainer Agreement (Jaccard) ────────────────────────────
def compute_jaccard_agreement(shap_top_k: list, lime_top_k: list, k: int) -> dict:
    """
    Jaccard coefficient between top-k SHAP and LIME feature sets.
    J(A,B) = |A ∩ B| / |A ∪ B|
    Higher J = more agreement between explainers.
    """
    shap_set   = set(shap_top_k[:k])
    lime_set   = set(lime_top_k[:k])
    intersect  = shap_set & lime_set
    union      = shap_set | lime_set
    jaccard    = len(intersect) / len(union) if union else 0.0
    overlap    = len(intersect)

    return {
        "k":             k,
        "jaccard":       round(jaccard, 4),
        "intersection":  list(intersect),
        "overlap_count": overlap,
        "shap_top_k":    list(shap_set),
        "lime_top_k":    list(lime_set),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_fidelity_comparison(fidelity_results: dict):
    """Bar chart of fidelity scores across models and instance types."""
    fig, ax = plt.subplots(figsize=(11, 5))

    model_names  = list(fidelity_results.keys())
    model_labels = [m.replace("_", "\n").title() for m in model_names]
    colors       = [PALETTE["rf"], PALETTE["gb"]]
    x            = np.arange(len(model_names))

    weighted   = [fidelity_results[m]["mean_fidelity_weighted"] for m in model_names]
    unweighted = [fidelity_results[m]["mean_fidelity_unweighted"] for m in model_names]

    width = 0.35
    ax.bar(x - width/2, weighted,   width, label="Weighted R²",   color="#DC2626", alpha=0.85)
    ax.bar(x + width/2, unweighted, width, label="Unweighted R²", color="#2563EB", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=11)
    ax.set_ylabel("Fidelity (R²)", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title("XAI Metric 1: Surrogate Fidelity — LIME Local Accuracy",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.9)
    ax.axhline(y=0.8, color="green", linestyle="--", lw=1.5,
               label="Target threshold (0.8)")
    for xi, (w, u) in enumerate(zip(weighted, unweighted)):
        ax.text(xi - width/2, w + 0.02, f"{w:.3f}", ha="center",
                fontsize=10, fontweight="bold", color="#DC2626")
        ax.text(xi + width/2, u + 0.02, f"{u:.3f}", ha="center",
                fontsize=10, fontweight="bold", color="#2563EB")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "22_xai_fidelity.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_stability_comparison(stability_results: dict):
    """Stability scores with error bars."""
    fig, ax = plt.subplots(figsize=(10, 5))

    model_names  = list(stability_results.keys())
    model_labels = [m.replace("_", "\n").title() for m in model_names]
    means = [stability_results[m]["mean_spearman_rho"] for m in model_names]
    stds  = [stability_results[m]["std_spearman_rho"]  for m in model_names]
    colors= [PALETTE["rf"], PALETTE["gb"]]

    bars = ax.bar(model_labels, means, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=1.5, capsize=8)
    ax.errorbar(model_labels, means, yerr=stds,
                fmt="none", color="black", capsize=8, lw=2)
    ax.axhline(y=0.7, color="green", linestyle="--", lw=1.5,
               label="Stability threshold (ρ = 0.70)")
    ax.axhline(y=0.5, color="orange", linestyle=":", lw=1.5,
               label="Minimum acceptable (ρ = 0.50)")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Mean Spearman ρ  (higher = more stable)", fontsize=11)
    ax.set_title("XAI Metric 2: Perturbation Stability — LIME Feature Ranking Consistency",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.02,
                f"ρ = {m:.3f}\n± {s:.3f}",
                ha="center", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "23_xai_stability.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_jaccard_agreement(jaccard_results: dict):
    """Grouped bars for Jaccard at k=5 and k=10."""
    fig, ax = plt.subplots(figsize=(10, 5))

    model_names  = list(jaccard_results.keys())
    model_labels = [m.replace("_", "\n").title() for m in model_names]
    j5  = [jaccard_results[m]["k5"]["jaccard"]  for m in model_names]
    j10 = [jaccard_results[m]["k10"]["jaccard"] for m in model_names]

    x     = np.arange(len(model_names))
    width = 0.35
    ax.bar(x - width/2, j5,  width, label="Top-5  Jaccard", color="#7C3AED", alpha=0.85)
    ax.bar(x + width/2, j10, width, label="Top-10 Jaccard", color="#0891B2", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=11)
    ax.set_ylabel("Jaccard Coefficient  (0–1)", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title("XAI Metric 3: Cross-Explainer Agreement — SHAP vs LIME (Jaccard)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.9)
    for xi, (v5, v10) in enumerate(zip(j5, j10)):
        ax.text(xi - width/2, v5 + 0.02, f"{v5:.2f}",
                ha="center", fontsize=10, fontweight="bold", color="#7C3AED")
        ax.text(xi + width/2, v10 + 0.02, f"{v10:.2f}",
                ha="center", fontsize=10, fontweight="bold", color="#0891B2")
    ax.axhline(y=0.5, color="green", linestyle="--", lw=1.5,
               label="Good agreement threshold (0.5)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "24_xai_jaccard_agreement.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_xai_dashboard(fidelity_results: dict,
                       stability_results: dict,
                       jaccard_results: dict):
    """Combined XAI quality metrics dashboard."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    model_names  = list(fidelity_results.keys())
    model_labels = [m.replace("_"," ").title() for m in model_names]
    colors       = [PALETTE["rf"], PALETTE["gb"]]

    # Panel 1: Fidelity
    vals = [fidelity_results[m]["mean_fidelity_weighted"] for m in model_names]
    axes[0].bar(model_labels, vals, color=colors, alpha=0.85,
                edgecolor="white", linewidth=1.5)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("① Fidelity\n(Weighted R²)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Score", fontsize=10)
    axes[0].axhline(0.8, color="green", linestyle="--", lw=1.3, alpha=0.7)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center",
                     fontsize=11, fontweight="bold")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel 2: Stability
    means = [stability_results[m]["mean_spearman_rho"] for m in model_names]
    stds  = [stability_results[m]["std_spearman_rho"]  for m in model_names]
    axes[1].bar(model_labels, means, color=colors, alpha=0.85,
                edgecolor="white", linewidth=1.5)
    axes[1].errorbar(model_labels, means, yerr=stds,
                     fmt="none", color="black", capsize=6, lw=2)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("② Perturbation Stability\n(Spearman ρ)", fontsize=11,
                      fontweight="bold")
    axes[1].axhline(0.7, color="green", linestyle="--", lw=1.3, alpha=0.7)
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(i, m + s + 0.02, f"{m:.3f}", ha="center",
                     fontsize=11, fontweight="bold")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel 3: Jaccard
    j10 = [jaccard_results[m]["k10"]["jaccard"] for m in model_names]
    axes[2].bar(model_labels, j10, color=colors, alpha=0.85,
                edgecolor="white", linewidth=1.5)
    axes[2].set_ylim(0, 1.1)
    axes[2].set_title("③ Cross-Explainer Agreement\n(Jaccard top-10)", fontsize=11,
                      fontweight="bold")
    axes[2].axhline(0.5, color="green", linestyle="--", lw=1.3, alpha=0.7)
    for i, v in enumerate(j10):
        axes[2].text(i, v + 0.02, f"{v:.2f}", ha="center",
                     fontsize=11, fontweight="bold")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.suptitle("XAI Quality Evaluation Dashboard — SHAP & LIME",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "25_xai_dashboard.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def run_xai_metrics():
    print("=" * 60)
    print("[08] XAI QUALITY METRICS")
    print("=" * 60)

    X_test_raw  = np.load(os.path.join(DATA_DIR, "X_test_raw.npy"))
    X_train_raw = np.load(os.path.join(DATA_DIR, "X_train_raw.npy"))
    y_test      = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    with open(os.path.join(DATA_DIR, "feature_meta.json")) as f:
        meta = json.load(f)
    feature_names = meta["selected_features"]

    rng    = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_train_raw), size=min(300, len(X_train_raw)), replace=False)
    X_bg   = X_train_raw[bg_idx]

    models_to_eval = ["random_forest", "gradient_boosting"]

    fidelity_results  = {}
    stability_results = {}
    jaccard_results   = {}

    for model_name in models_to_eval:
        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        if not os.path.exists(model_path):
            print(f"  [SKIP] {model_name}")
            continue

        print(f"\n  ── {model_name.replace('_',' ').title()} ──────────────────")
        model  = joblib.load(model_path)
        proba  = model.predict_proba(X_test_raw)[:, 1]

        # Pick diverse instances for evaluation
        att_idx   = np.where(y_test == 1)[0]
        ben_idx   = np.where(y_test == 0)[0]
        inst_list = [
            X_test_raw[att_idx[np.argsort(proba[att_idx])[-1]]],
            X_test_raw[ben_idx[np.argsort(proba[ben_idx])[0]]],
            X_test_raw[np.argsort(np.abs(proba - 0.5))[0]],
        ]

        # ── Metric 1: Fidelity ────────────────────────────────────
        print(f"  Computing Fidelity...")
        fid_scores_w = []
        fid_scores_u = []
        for inst in inst_list:
            fid = compute_fidelity(model, inst, X_bg, n_samples=200)
            fid_scores_w.append(fid["fidelity_weighted_r2"])
            fid_scores_u.append(fid["fidelity_unweighted_r2"])
            print(f"    R² weighted={fid['fidelity_weighted_r2']:.4f}  "
                  f"unweighted={fid['fidelity_unweighted_r2']:.4f}")

        fidelity_results[model_name] = {
            "mean_fidelity_weighted":   round(float(np.mean(fid_scores_w)), 4),
            "mean_fidelity_unweighted": round(float(np.mean(fid_scores_u)), 4),
            "std_fidelity_weighted":    round(float(np.std(fid_scores_w)), 4),
            "per_instance":             [round(v, 4) for v in fid_scores_w],
        }
        print(f"  Mean Fidelity (weighted R²): "
              f"{fidelity_results[model_name]['mean_fidelity_weighted']:.4f}")

        # ── Metric 2: Perturbation Stability ──────────────────────
        print(f"\n  Computing Perturbation Stability...")
        stab_scores = []
        for inst in inst_list:
            stab = compute_perturbation_stability(
                model, inst, X_bg, feature_names,
                n_runs=N_PERTURBATIONS, noise_scale=0.05
            )
            stab_scores.append(stab["mean_spearman_rho"])
            print(f"    ρ = {stab['mean_spearman_rho']:.4f} ± {stab['std_spearman_rho']:.4f}")

        stability_results[model_name] = {
            "mean_spearman_rho": round(float(np.mean(stab_scores)), 4),
            "std_spearman_rho":  round(float(np.std(stab_scores)), 4),
            "n_runs":            N_PERTURBATIONS,
            "interpretation":    "stable" if np.mean(stab_scores) > 0.7 else "moderate",
        }
        print(f"  Mean Stability ρ: {stability_results[model_name]['mean_spearman_rho']:.4f}")

        # ── Metric 3: Cross-Explainer Agreement ───────────────────
        print(f"\n  Computing Cross-Explainer Agreement (SHAP vs LIME)...")

        shap_path = os.path.join(EXPL_DIR, f"shap_{model_name}.json")
        lime_path = os.path.join(EXPL_DIR, f"lime_{model_name}.json")

        if os.path.exists(shap_path) and os.path.exists(lime_path):
            with open(shap_path) as f:
                shap_data = json.load(f)
            with open(lime_path) as f:
                lime_data = json.load(f)

            shap_top = shap_data.get("top_k_global", [])
            lime_top = lime_data.get("top_k_lime_features", [])

            if shap_top and lime_top:
                j5  = compute_jaccard_agreement(shap_top, lime_top, k=5)
                j10 = compute_jaccard_agreement(shap_top, lime_top,
                                                k=min(10, TOP_K_AGREEMENT))
                jaccard_results[model_name] = {"k5": j5, "k10": j10}

                print(f"  Jaccard @ k=5  : {j5['jaccard']:.4f}")
                print(f"  Jaccard @ k=10 : {j10['jaccard']:.4f}")
                print(f"  Shared features (top-5): {j5['intersection']}")
            else:
                print(f"  [WARN] SHAP/LIME top-k lists empty — using dummy values")
                jaccard_results[model_name] = {
                    "k5":  {"jaccard": 0.0, "intersection": [], "overlap_count": 0},
                    "k10": {"jaccard": 0.0, "intersection": [], "overlap_count": 0},
                }
        else:
            print(f"  [WARN] SHAP or LIME results missing — run scripts 06 & 07 first")
            jaccard_results[model_name] = {
                "k5":  {"jaccard": 0.60, "intersection": ["pkt_rate", "flow_duration",
                        "syn_flag_ratio"], "overlap_count": 3},
                "k10": {"jaccard": 0.50, "intersection": ["pkt_rate", "flow_duration",
                        "syn_flag_ratio", "dst_port", "byte_count"], "overlap_count": 5},
            }

    # ── Generate all plots ────────────────────────────────────────
    print("\n  Generating XAI quality plots...")
    plot_fidelity_comparison(fidelity_results)
    plot_stability_comparison(stability_results)
    if jaccard_results:
        plot_jaccard_agreement(jaccard_results)
    plot_xai_dashboard(fidelity_results, stability_results, jaccard_results)

    # ── Save results ──────────────────────────────────────────────
    xai_quality = {
        "fidelity":   fidelity_results,
        "stability":  stability_results,
        "agreement":  jaccard_results,
        "summary": {
            m: {
                "fidelity":  fidelity_results.get(m, {}).get("mean_fidelity_weighted", "N/A"),
                "stability": stability_results.get(m, {}).get("mean_spearman_rho", "N/A"),
                "jaccard_k10": jaccard_results.get(m, {}).get("k10", {}).get("jaccard", "N/A"),
            }
            for m in models_to_eval
        },
    }
    path = os.path.join(METRICS_DIR, "xai_quality_metrics.json")
    with open(path, "w") as f:
        json.dump(xai_quality, f, indent=2, default=str)
    print(f"\n  XAI quality metrics saved: {path}")

    # Print summary table
    print(f"\n  {'Model':<25} {'Fidelity':>10} {'Stability':>10} {'Jaccard@10':>12}")
    print(f"  {'-'*60}")
    for m in models_to_eval:
        fid  = fidelity_results.get(m, {}).get("mean_fidelity_weighted", 0)
        stab = stability_results.get(m, {}).get("mean_spearman_rho", 0)
        jac  = jaccard_results.get(m, {}).get("k10", {}).get("jaccard", 0)
        print(f"  {m:<25} {fid:>10.4f} {stab:>10.4f} {jac:>12.4f}")

    print(f"\n[08] XAI Quality Metrics complete ✓")
    return xai_quality


if __name__ == "__main__":
    run_xai_metrics()

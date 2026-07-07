# =============================================================================
# 07_lime_explainability.py
# LIME (Local Interpretable Model-agnostic Explanations) implemented from
# scratch using linear surrogate models fitted on perturbed neighbourhoods.
#
# Algorithm (Ribeiro et al., 2016):
#   1. Perturb the input instance by sampling from a Gaussian around it
#   2. Weight samples by proximity to the original (RBF kernel)
#   3. Fit a sparse Ridge regression as the linear surrogate
#   4. Use surrogate coefficients as feature contributions (LIME weights)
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

from sklearn.linear_model  import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR, MODELS_DIR, PLOTS_DIR, EXPL_DIR, METRICS_DIR,
    PLOT_DPI, PLOT_STYLE, PALETTE,
    N_LIME_SAMPLES, N_LIME_FEATURES, LIME_INSTANCES,
    RANDOM_SEED, TOP_K_AGREEMENT
)

plt.style.use(PLOT_STYLE)
os.makedirs(EXPL_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)


# ── LIME implementation ────────────────────────────────────────────────────────
class LIMEExplainer:
    """
    Local Interpretable Model-agnostic Explanations (LIME) for tabular data.
    Implements the core algorithm from Ribeiro, Singh & Guestrin (2016).
    """

    def __init__(
        self,
        n_samples:    int   = 200,
        n_features:   int   = 10,
        kernel_width: float = 0.75,
        random_state: int   = 42,
    ):
        self.n_samples    = n_samples
        self.n_features   = n_features
        self.kernel_width = kernel_width
        self.rng          = np.random.default_rng(random_state)

    def _rbf_kernel(self, distances: np.ndarray) -> np.ndarray:
        """Radial Basis Function proximity kernel."""
        return np.exp(-(distances ** 2) / (self.kernel_width ** 2))

    def explain_instance(
        self,
        instance:      np.ndarray,
        predict_fn,
        X_background:  np.ndarray,
        feature_names: list,
    ) -> dict:
        """
        Generate a LIME explanation for a single instance.

        Parameters
        ----------
        instance      : (n_features,) array — the instance to explain
        predict_fn    : callable returning probabilities (shape [n, 2])
        X_background  : (n_bg, n_features) — background data for sampling dist
        feature_names : list of feature names

        Returns
        -------
        dict with keys: weights, base_prediction, top_features
        """
        n_feat = len(feature_names)

        # ── Step 1: Estimate feature distribution from background data ────────
        means = X_background.mean(axis=0)
        stds  = X_background.std(axis=0) + 1e-8

        # ── Step 2: Sample perturbed neighbourhood ────────────────────────────
        # Sample from N(instance, std) — Gaussian neighbourhood
        Z = self.rng.normal(
            loc   = instance,
            scale = stds * 0.2,
            size  = (self.n_samples, n_feat)
        )
        # Include original instance
        Z = np.vstack([instance.reshape(1, -1), Z])

        # ── Step 3: Obtain model predictions on neighbourhood ─────────────────
        model_preds = predict_fn(Z)[:, 1]   # P(attack)

        # ── Step 4: Compute proximity weights via RBF kernel ──────────────────
        # Normalised Euclidean distance from original instance
        diffs     = (Z - instance) / (stds + 1e-8)
        distances = np.sqrt((diffs ** 2).sum(axis=1))
        weights   = self._rbf_kernel(distances)

        # ── Step 5: Fit weighted sparse Ridge surrogate ───────────────────────
        surrogate = Ridge(alpha=1.0, fit_intercept=True)
        surrogate.fit(Z, model_preds, sample_weight=weights)

        coefficients  = surrogate.coef_          # LIME feature weights
        base_pred     = float(surrogate.intercept_)
        pred_original = float(predict_fn(instance.reshape(1, -1))[0, 1])

        # ── Step 6: Select top-k features by absolute coefficient ─────────────
        sorted_idx  = np.argsort(np.abs(coefficients))[::-1][:self.n_features]
        top_features= [
            {
                "feature": feature_names[i],
                "weight":  float(coefficients[i]),
                "rank":    int(rank),
            }
            for rank, i in enumerate(sorted_idx, 1)
        ]

        return {
            "lime_weights":     {f: float(c) for f, c in zip(feature_names, coefficients)},
            "base_prediction":  base_pred,
            "pred_probability": pred_original,
            "surrogate_r2":     float(surrogate.score(Z, model_preds, sample_weight=weights)),
            "top_features":     top_features,
            "top_k_feature_names": [t["feature"] for t in top_features],
        }


# ── Plotting functions ────────────────────────────────────────────────────────
def plot_lime_instance(explanation: dict, instance_idx: int,
                       y_true: int, model_name: str):
    """Horizontal bar chart of LIME feature weights for one instance."""
    top = explanation["top_features"][:N_LIME_FEATURES]

    feats  = [t["feature"] for t in top][::-1]
    weights= [t["weight"]  for t in top][::-1]
    colors = ["#DC2626" if w > 0 else "#2563EB" for w in weights]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(np.arange(len(feats)), weights, color=colors,
                   edgecolor="white", linewidth=0.8, height=0.7, alpha=0.88)
    ax.axvline(0, color="#333333", lw=1.5, zorder=5)
    ax.set_yticks(np.arange(len(feats)))
    ax.set_yticklabels(feats, fontsize=10)
    ax.set_xlabel("LIME Feature Weight  (surrogate coefficient)", fontsize=11)

    true_str = "ATTACK" if y_true == 1 else "BENIGN"
    pred_p   = explanation["pred_probability"]
    pred_str = "ATTACK" if pred_p >= 0.5 else "BENIGN"
    r2_str   = f"{explanation['surrogate_r2']:.3f}"

    ax.set_title(
        f"LIME Local Explanation — Instance #{instance_idx}\n"
        f"True: {true_str}  |  Predicted: {pred_str}  "
        f"(P(attack) = {pred_p:.3f})\n"
        f"Surrogate R² = {r2_str}",
        fontsize=11, fontweight="bold",
    )

    legend = [Patch(facecolor="#DC2626", label="Supports ATTACK"),
              Patch(facecolor="#2563EB", label="Supports BENIGN")]
    ax.legend(handles=legend, loc="lower right", fontsize=9, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR,
                        f"20_lime_{model_name}_inst{instance_idx}.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_lime_vs_shap_comparison(
    lime_weights: dict, shap_weights: dict,
    feature_names: list, instance_idx: int, model_name: str
):
    """Side-by-side comparison of LIME and SHAP explanations."""
    top_k = 10
    feats = feature_names[:top_k]

    lime_vals = np.array([lime_weights.get(f, 0) for f in feats])
    shap_vals = np.array([shap_weights.get(f, 0) for f in feats])

    # Normalise to [-1, 1] for visual comparison
    def norm(v):
        mx = np.abs(v).max()
        return v / (mx + 1e-9)

    lime_n = norm(lime_vals)
    shap_n = norm(shap_vals)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, vals, method, cmap in zip(
        axes, [lime_n, shap_n], ["LIME", "SHAP"], ["Blues", "Reds"]
    ):
        colors = ["#DC2626" if v > 0 else "#2563EB" for v in vals[::-1]]
        ax.barh(np.arange(len(feats)), vals[::-1],
                color=colors, edgecolor="white", linewidth=0.8,
                height=0.7, alpha=0.88)
        ax.axvline(0, color="black", lw=1.5)
        ax.set_yticks(np.arange(len(feats)))
        ax.set_yticklabels(feats[::-1], fontsize=9.5)
        ax.set_xlabel("Normalised Weight", fontsize=10)
        ax.set_title(f"{method} Explanation", fontsize=12, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        f"LIME vs SHAP — Instance #{instance_idx} — {model_name.replace('_',' ').title()}",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR,
                        f"21_lime_vs_shap_{model_name}_inst{instance_idx}.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def run_lime():
    print("=" * 60)
    print("[07] LIME EXPLAINABILITY")
    print("=" * 60)

    # Load data
    X_test_raw = np.load(os.path.join(DATA_DIR, "X_test_raw.npy"))
    y_test     = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    X_train_raw= np.load(os.path.join(DATA_DIR, "X_train_raw.npy"))

    with open(os.path.join(DATA_DIR, "feature_meta.json")) as f:
        meta = json.load(f)
    feature_names = meta["selected_features"]

    # Background data (random sample of training set)
    rng    = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_train_raw), size=min(500, len(X_train_raw)),
                        replace=False)
    X_bg   = X_train_raw[bg_idx]

    models_to_explain = {
        "random_forest":     ("Random Forest",     X_test_raw),
        "gradient_boosting": ("Gradient Boosting", X_test_raw),
    }

    lime_explainer = LIMEExplainer(
        n_samples    = N_LIME_SAMPLES,
        n_features   = N_LIME_FEATURES,
        kernel_width = 0.75,
        random_state = RANDOM_SEED,
    )

    all_lime_results = {}

    for model_name, (model_label, X_input) in models_to_explain.items():
        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        if not os.path.exists(model_path):
            print(f"  [SKIP] {model_name}")
            continue

        print(f"\n  ── {model_label} ──────────────────────────")
        model = joblib.load(model_path)
        proba = model.predict_proba(X_input)[:, 1]

        # Select representative instances
        attack_idx = np.where(y_test == 1)[0]
        benign_idx = np.where(y_test == 0)[0]
        high_atk   = attack_idx[np.argsort(proba[attack_idx])[-1]]
        high_ben   = benign_idx[np.argsort(proba[benign_idx])[0]]
        borderline = np.argsort(np.abs(proba - 0.5))[0]
        fp_cands   = np.where((y_test == 0) & (proba >= 0.5))[0]
        fn_cands   = np.where((y_test == 1) & (proba < 0.5))[0]

        instances = {
            "high_confidence_attack": int(high_atk),
            "high_confidence_benign": int(high_ben),
            "borderline":            int(borderline),
        }
        if len(fp_cands) > 0:
            instances["false_positive"] = int(fp_cands[0])
        if len(fn_cands) > 0:
            instances["false_negative"] = int(fn_cands[0])

        model_results = {}

        for inst_name, inst_idx in instances.items():
            print(f"\n    Explaining: {inst_name} (idx={inst_idx})")
            row = X_input[inst_idx]

            expl = lime_explainer.explain_instance(
                instance      = row,
                predict_fn    = model.predict_proba,
                X_background  = X_bg,
                feature_names = feature_names,
            )
            expl["instance_idx"]  = inst_idx
            expl["instance_type"] = inst_name
            expl["true_label"]    = int(y_test[inst_idx])

            print(f"      P(attack)    = {expl['pred_probability']:.3f}")
            print(f"      Surrogate R² = {expl['surrogate_r2']:.3f}")
            print(f"      Top 5 features:")
            for t in expl["top_features"][:5]:
                direction = "→ ATTACK" if t["weight"] > 0 else "→ BENIGN"
                print(f"        {t['feature']:<28} "
                      f"w={t['weight']:+.4f}  {direction}")

            plot_lime_instance(expl, inst_idx, y_test[inst_idx], model_name)

            # Compare with SHAP if available
            shap_path = os.path.join(EXPL_DIR, f"shap_{model_name}.json")
            if os.path.exists(shap_path):
                with open(shap_path) as f:
                    shap_data = json.load(f)
                # Use global importance as proxy for local comparison
                shap_weights = shap_data.get("global_importance", {})
                if shap_weights:
                    plot_lime_vs_shap_comparison(
                        expl["lime_weights"], shap_weights,
                        feature_names, inst_idx, model_name
                    )

            model_results[inst_name] = expl

        # Top-k for cross-explainer comparison
        all_lime_weights = {}
        for inst_name, expl in model_results.items():
            for feat, w in expl["lime_weights"].items():
                all_lime_weights[feat] = all_lime_weights.get(feat, 0) + abs(w)

        top_k_lime = sorted(all_lime_weights.items(),
                            key=lambda x: x[1], reverse=True)
        top_k_lime_names = [f for f, _ in top_k_lime[:TOP_K_AGREEMENT]]

        lime_output = {
            "model":               model_name,
            "instances":           model_results,
            "top_k_lime_features": top_k_lime_names,
            "avg_surrogate_r2":    float(np.mean([
                v["surrogate_r2"] for v in model_results.values()
            ])),
        }
        all_lime_results[model_name] = lime_output

        path = os.path.join(EXPL_DIR, f"lime_{model_name}.json")
        with open(path, "w") as f:
            json.dump(lime_output, f, indent=2, default=str)
        print(f"\n  LIME results saved: {path}")
        print(f"  Average surrogate R²: {lime_output['avg_surrogate_r2']:.4f}")

    # Save combined
    with open(os.path.join(EXPL_DIR, "lime_all_models.json"), "w") as f:
        json.dump(all_lime_results, f, indent=2, default=str)

    print(f"\n[07] LIME Explainability complete ✓")
    return all_lime_results


if __name__ == "__main__":
    run_lime()

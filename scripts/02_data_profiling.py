# =============================================================================
# 02_data_profiling.py
# Comprehensive dataset profiling and Exploratory Data Analysis (EDA)
# for the Gotham 2025 synthetic IoT network traffic dataset.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_PATH, PLOTS_DIR, METRICS_DIR,
    PLOT_DPI, PLOT_STYLE, PALETTE, TARGET_COLUMN
)

plt.style.use(PLOT_STYLE)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)


def profile_dataset(df: pd.DataFrame) -> dict:
    """Run full statistical profile of the dataset."""
    profile = {}

    # Basic shape
    profile["n_rows"]    = int(len(df))
    profile["n_cols"]    = int(df.shape[1])
    profile["n_features"]= int(df.shape[1] - 2)      # exclude label + attack_type
    profile["n_benign"]  = int((df[TARGET_COLUMN] == 0).sum())
    profile["n_attack"]  = int((df[TARGET_COLUMN] == 1).sum())
    profile["imbalance_ratio"] = round(profile["n_attack"] / profile["n_rows"], 4)

    # Missing values
    miss = df.isnull().sum()
    profile["missing_values"] = miss[miss > 0].to_dict()
    profile["total_missing"]  = int(miss.sum())

    # Duplicates
    profile["n_duplicates"] = int(df.duplicated().sum())

    # Data types
    dtypes = df.dtypes.astype(str).to_dict()
    profile["dtypes"] = dtypes

    # Numerical summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != TARGET_COLUMN]
    summary = df[numeric_cols].describe().round(4)
    profile["numeric_summary"] = summary.to_dict()

    # Attack type distribution
    if "attack_type" in df.columns:
        profile["attack_distribution"] = df["attack_type"].value_counts().to_dict()

    return profile


def plot_label_distribution(df: pd.DataFrame):
    """Bar chart of class distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Binary
    counts = df[TARGET_COLUMN].value_counts()
    colors = [PALETTE["benign"], PALETTE["attack"]]
    axes[0].bar(["Benign (0)", "Attack (1)"], counts.values, color=colors,
                edgecolor="white", linewidth=1.5, alpha=0.9)
    axes[0].set_title("Binary Label Distribution", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Sample Count", fontsize=11)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 200, f"{v:,}\n({100*v/len(df):.1f}%)",
                     ha="center", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, max(counts.values) * 1.15)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Attack types
    atk = df[df[TARGET_COLUMN] == 1]["attack_type"].value_counts()
    cmap = plt.cm.Reds(np.linspace(0.4, 0.9, len(atk)))
    axes[1].barh(atk.index.tolist(), atk.values, color=cmap,
                 edgecolor="white", linewidth=1)
    axes[1].set_title("Attack Type Breakdown", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Sample Count", fontsize=11)
    for i, v in enumerate(atk.values):
        axes[1].text(v + 50, i, f"{v:,}", va="center", fontsize=9)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.suptitle("Gotham 2025 — Class Distribution Overview",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "01_label_distribution.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_feature_distributions(df: pd.DataFrame):
    """Distribution plots for key numerical features."""
    key_features = [
        "pkt_rate", "byte_count", "flow_duration", "inter_arrival",
        "pkt_size_mean", "syn_flag_ratio", "src_ip_entropy", "payload_entropy"
    ]
    key_features = [f for f in key_features if f in df.columns]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, feat in enumerate(key_features):
        benign = df[df[TARGET_COLUMN] == 0][feat].dropna()
        attack = df[df[TARGET_COLUMN] == 1][feat].dropna()

        axes[i].hist(benign, bins=40, alpha=0.6, color=PALETTE["benign"],
                     label="Benign", density=True, edgecolor="none")
        axes[i].hist(attack, bins=40, alpha=0.6, color=PALETTE["attack"],
                     label="Attack", density=True, edgecolor="none")
        axes[i].set_title(feat.replace("_", " ").title(), fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Value", fontsize=8)
        axes[i].set_ylabel("Density", fontsize=8)
        axes[i].legend(fontsize=8)
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

    plt.suptitle("Feature Distributions — Benign vs Attack Traffic",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "02_feature_distributions.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of numerical features."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != TARGET_COLUMN][:18]

    corr = df[numeric_cols].corr().round(2)
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, linewidths=0.3,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Feature Correlation Matrix — Gotham 2025 Dataset",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "03_correlation_heatmap.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_missing_values(df: pd.DataFrame):
    """Visualise missing value patterns."""
    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=True)

    if len(miss) == 0:
        print("  [info] No missing values found.")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.Oranges(np.linspace(0.4, 0.9, len(miss)))
    ax.barh(miss.index.tolist(), miss.values, color=colors,
            edgecolor="white", linewidth=1)
    ax.set_title("Missing Values per Feature", fontsize=12, fontweight="bold")
    ax.set_xlabel("Missing Count", fontsize=10)
    for i, v in enumerate(miss.values):
        ax.text(v + 5, i, f"{v} ({100*v/len(df):.1f}%)", va="center", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "04_missing_values.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_boxplots(df: pd.DataFrame):
    """Boxplots comparing key features across label classes."""
    features = ["pkt_rate", "flow_duration", "byte_count",
                "pkt_size_mean", "src_ip_entropy", "payload_entropy"]
    features = [f for f in features if f in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        data_b = df[df[TARGET_COLUMN] == 0][feat].dropna()
        data_a = df[df[TARGET_COLUMN] == 1][feat].dropna()
        bp = axes[i].boxplot(
            [data_b, data_a],
            labels=["Benign", "Attack"],
            patch_artist=True,
            medianprops=dict(color="black", linewidth=2),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
        )
        bp["boxes"][0].set_facecolor(PALETTE["benign"] + "88")
        bp["boxes"][1].set_facecolor(PALETTE["attack"] + "88")
        axes[i].set_title(feat.replace("_", " ").title(),
                          fontsize=11, fontweight="bold")
        axes[i].spines["top"].set_visible(False)
        axes[i].spines["right"].set_visible(False)

    plt.suptitle("Feature Distributions — Boxplot by Class",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "05_boxplots.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def run_profiling():
    print("=" * 60)
    print("[02] DATA PROFILING & EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    if not os.path.exists(DATASET_PATH):
        print(f"  [ERROR] Dataset not found at {DATASET_PATH}")
        print("  Run 01_generate_dataset.py first.")
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    print(f"\n  Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Run profiling
    profile = profile_dataset(df)

    print(f"\n  Basic Info:")
    print(f"    Rows         : {profile['n_rows']:,}")
    print(f"    Columns      : {profile['n_cols']}")
    print(f"    Benign       : {profile['n_benign']:,}")
    print(f"    Attack       : {profile['n_attack']:,}")
    print(f"    Imbalance    : {profile['imbalance_ratio']*100:.1f}% attacks")
    print(f"    Duplicates   : {profile['n_duplicates']:,}")
    print(f"    Missing vals : {profile['total_missing']:,}")

    print(f"\n  Attack Type Distribution:")
    for k, v in profile["attack_distribution"].items():
        print(f"    {k:<25} {v:>6,}")

    # Save profile
    profile_path = os.path.join(METRICS_DIR, "dataset_profile.json")
    with open(profile_path, "w") as f:
        json.dump(profile, f, indent=2, default=str)
    print(f"\n  Profile saved : {profile_path}")

    # Generate all plots
    print("\n  Generating EDA plots...")
    plot_label_distribution(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_missing_values(df)
    plot_boxplots(df)

    print(f"\n[02] Profiling complete ✓")
    return df, profile


if __name__ == "__main__":
    run_profiling()

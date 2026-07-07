# =============================================================================
# 03_preprocessing.py
# Full preprocessing pipeline:
#   - Missing value imputation
#   - Duplicate removal
#   - Categorical encoding
#   - Feature scaling
#   - SMOTE oversampling (implemented from scratch using sklearn KNN)
#   - Stratified train / validation / test split
#   - Feature selection using mutual information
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

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_PATH, PROCESSED_PATH, DATA_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR,
    TARGET_COLUMN, RANDOM_SEED, TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    TOP_K_FEATURES, SMOTE_K, PLOT_DPI, PLOT_STYLE
)

plt.style.use(PLOT_STYLE)


# ── SMOTE implementation (no external dependency) ─────────────────────────────
class SimpleSMOTE:
    """
    Synthetic Minority Oversampling Technique.
    Implemented from scratch using sklearn NearestNeighbors.
    Reference: Chawla et al. (2002)
    """
    def __init__(self, k_neighbors: int = 5, random_state: int = 42):
        self.k = k_neighbors
        self.rng = np.random.default_rng(random_state)

    def fit_resample(self, X: np.ndarray, y: np.ndarray):
        classes, counts = np.unique(y, return_counts=True)
        majority_class   = classes[np.argmax(counts)]
        minority_class   = classes[np.argmin(counts)]
        n_majority       = np.max(counts)
        n_minority       = np.min(counts)
        n_to_generate    = n_majority - n_minority

        X_min = X[y == minority_class]

        # Fit k-NN on minority samples
        nn = NearestNeighbors(n_neighbors=self.k + 1, algorithm="ball_tree")
        nn.fit(X_min)
        distances, indices = nn.kneighbors(X_min)
        indices = indices[:, 1:]  # exclude self

        synthetic = []
        for _ in range(n_to_generate):
            idx      = self.rng.integers(0, len(X_min))
            nn_idx   = self.rng.integers(0, self.k)
            neighbor = X_min[indices[idx, nn_idx]]
            alpha    = self.rng.uniform(0, 1)
            synthetic.append(X_min[idx] + alpha * (neighbor - X_min[idx]))

        X_synthetic = np.array(synthetic)
        y_synthetic = np.full(n_to_generate, minority_class)

        X_resampled = np.vstack([X, X_synthetic])
        y_resampled = np.concatenate([y, y_synthetic])

        # Shuffle
        perm = self.rng.permutation(len(X_resampled))
        return X_resampled[perm], y_resampled[perm]


def load_and_clean(path: str) -> pd.DataFrame:
    """Load dataset, remove duplicates, handle invalid records."""
    df = pd.read_csv(path)
    n_raw = len(df)

    # Remove exact duplicates
    df = df.drop_duplicates()
    n_after_dup = len(df)
    print(f"  Duplicates removed : {n_raw - n_after_dup:,}")

    # Remove structurally invalid rows
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df.dropna(subset=[TARGET_COLUMN])  # label must exist
    n_after_invalid = len(df)
    print(f"  Invalid rows removed: {n_after_dup - n_after_invalid:,}")
    print(f"  Clean dataset shape : {df.shape}")
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numeric, mode for categorical."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols     = df.select_dtypes(include=["object"]).columns.tolist()
    cat_cols     = [c for c in cat_cols if c not in ["attack_type"]]

    missing_before = df.isnull().sum().sum()

    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col]    = df[col].fillna(median_val)
            print(f"  Imputed (median)  : {col}")

    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col]  = df[col].fillna(mode_val)
            print(f"  Imputed (mode)    : {col}")

    missing_after = df.isnull().sum().sum()
    print(f"  Missing: {missing_before:,} → {missing_after:,}")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical columns."""
    # Drop attack_type — it is a data leakage column (label granularity info)
    # Keep it separate for analysis but drop from features
    if "attack_type" in df.columns:
        df = df.drop(columns=["attack_type"])

    # protocol and flag are already encoded as integers in synthetic data
    # device_type is already integer — no encoding needed
    print(f"  Encoding complete. Shape: {df.shape}")
    return df


def select_features(X: np.ndarray, y: np.ndarray,
                    feature_names: list, k: int) -> tuple:
    """
    Select top-k features using Mutual Information score.
    Mutual information captures both linear and non-linear relationships.
    """
    print(f"\n  Running Mutual Information feature selection...")
    mi_scores = mutual_info_classif(X, y, random_state=RANDOM_SEED)
    mi_series = pd.Series(mi_scores, index=feature_names).sort_values(ascending=False)

    selected = mi_series.head(k).index.tolist()
    print(f"  Features before selection : {len(feature_names)}")
    print(f"  Features after selection  : {k}")
    print(f"\n  Top {k} features by Mutual Information:")
    for feat, score in mi_series.head(k).items():
        print(f"    {feat:<28} MI = {score:.4f}")

    return selected, mi_series


def plot_mutual_information(mi_series: pd.Series):
    """Bar chart of feature MI scores."""
    top = mi_series.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top)))[::-1]
    ax.barh(top.index[::-1].tolist(), top.values[::-1],
            color=colors, edgecolor="white", linewidth=1)
    ax.set_title("Feature Selection — Mutual Information Scores (Top 20)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Mutual Information Score", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, v in enumerate(top.values[::-1]):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8.5)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "06_mutual_information.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def plot_class_balance(y_before: np.ndarray, y_after: np.ndarray):
    """Show class balance before and after SMOTE."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    labels = ["Benign", "Attack"]
    colors = ["#2563EB", "#DC2626"]

    for ax, y, title in zip(axes, [y_before, y_after],
                             ["Before SMOTE", "After SMOTE"]):
        vals = [np.sum(y == 0), np.sum(y == 1)]
        bars = ax.bar(labels, vals, color=colors, alpha=0.85,
                      edgecolor="white", linewidth=1.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Count", fontsize=10)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 200,
                    f"{v:,}\n({100*v/sum(vals):.1f}%)",
                    ha="center", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Class Balance — Training Set (Before vs After SMOTE)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "07_smote_balance.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  [plot] {path}")


def run_preprocessing():
    print("=" * 60)
    print("[03] PREPROCESSING PIPELINE")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    # ── Step 1: Load & clean ─────────────────────────────────────
    print("\n  Step 1: Load & clean")
    df = load_and_clean(DATASET_PATH)

    # ── Step 2: Impute missing values ────────────────────────────
    print("\n  Step 2: Impute missing values")
    df = impute_missing(df)

    # ── Step 3: Encode categorical ───────────────────────────────
    print("\n  Step 3: Encode features")
    df = encode_features(df)

    # ── Step 4: Separate features / target ───────────────────────
    y = df[TARGET_COLUMN].values.astype(int)
    X_df = df.drop(columns=[TARGET_COLUMN])
    feature_names = X_df.columns.tolist()
    X = X_df.values.astype(float)

    print(f"\n  Features : {X.shape[1]}")
    print(f"  Samples  : {X.shape[0]:,}")

    # ── Step 5: Feature selection ────────────────────────────────
    print("\n  Step 4: Feature selection (Mutual Information)")
    selected_features, mi_series = select_features(X, y, feature_names, TOP_K_FEATURES)
    plot_mutual_information(mi_series)

    selected_idx = [feature_names.index(f) for f in selected_features]
    X_selected   = X[:, selected_idx]

    # ── Step 6: Train / Val / Test split ─────────────────────────
    print(f"\n  Step 5: Stratified split  "
          f"({int(TRAIN_RATIO*100)}/{int(VAL_RATIO*100)}/{int(TEST_RATIO*100)})")

    val_test_ratio = VAL_RATIO + TEST_RATIO
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_selected, y, test_size=val_test_ratio,
        stratify=y, random_state=RANDOM_SEED
    )
    val_frac = VAL_RATIO / val_test_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_frac),
        stratify=y_temp, random_state=RANDOM_SEED
    )

    print(f"  Train : {X_train.shape[0]:,}  Attack={y_train.sum():,}")
    print(f"  Val   : {X_val.shape[0]:,}    Attack={y_val.sum():,}")
    print(f"  Test  : {X_test.shape[0]:,}   Attack={y_test.sum():,}")

    # ── Step 7: Feature scaling (fit on train only) ───────────────
    print("\n  Step 6: Feature scaling (StandardScaler — fit on train only)")
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # ── Step 8: SMOTE on training set only ───────────────────────
    print("\n  Step 7: SMOTE oversampling (training set only)")
    y_train_before = y_train.copy()
    smote = SimpleSMOTE(k_neighbors=SMOTE_K, random_state=RANDOM_SEED)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_s, y_train)

    print(f"  Before SMOTE: {len(y_train_before):,}  "
          f"(Attack={y_train_before.sum():,})")
    print(f"  After  SMOTE: {len(y_train_bal):,}  "
          f"(Attack={y_train_bal.sum():,})")
    plot_class_balance(y_train_before, y_train_bal)

    # ── Step 9: Save all artifacts ─────────────────────────────────
    print("\n  Step 8: Saving artifacts")

    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train_bal)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train_bal)
    np.save(os.path.join(DATA_DIR, "X_val.npy"),   X_val_s)
    np.save(os.path.join(DATA_DIR, "y_val.npy"),   y_val)
    np.save(os.path.join(DATA_DIR, "X_test.npy"),  X_test_s)
    np.save(os.path.join(DATA_DIR, "y_test.npy"),  y_test)

    # Also save unscaled splits for tree-based models (they don't need scaling)
    np.save(os.path.join(DATA_DIR, "X_train_raw.npy"), X_train)
    np.save(os.path.join(DATA_DIR, "y_train_raw.npy"), y_train)
    np.save(os.path.join(DATA_DIR, "X_val_raw.npy"),   X_val)
    np.save(os.path.join(DATA_DIR, "X_test_raw.npy"),  X_test)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # Save feature names
    feature_meta = {
        "all_features":      feature_names,
        "selected_features": selected_features,
        "n_features":        len(selected_features),
        "mi_scores":         mi_series.to_dict(),
    }
    with open(os.path.join(DATA_DIR, "feature_meta.json"), "w") as f:
        json.dump(feature_meta, f, indent=2)

    # Save split metadata
    split_meta = {
        "n_train":       int(len(y_train_bal)),
        "n_val":         int(len(y_val)),
        "n_test":        int(len(y_test)),
        "train_attack":  int(y_train_bal.sum()),
        "val_attack":    int(y_val.sum()),
        "test_attack":   int(y_test.sum()),
        "random_seed":   RANDOM_SEED,
    }
    with open(os.path.join(DATA_DIR, "split_meta.json"), "w") as f:
        json.dump(split_meta, f, indent=2)

    print(f"  Data arrays saved to : {DATA_DIR}")
    print(f"  Scaler saved to      : {MODELS_DIR}/scaler.pkl")
    print(f"  Feature meta saved   : {DATA_DIR}/feature_meta.json")

    print(f"\n[03] Preprocessing complete ✓")
    return {
        "X_train": X_train_bal, "y_train": y_train_bal,
        "X_val":   X_val_s,     "y_val":   y_val,
        "X_test":  X_test_s,    "y_test":  y_test,
        "X_train_raw": X_train, "X_val_raw": X_val, "X_test_raw": X_test,
        "feature_names": selected_features,
        "scaler": scaler,
    }


if __name__ == "__main__":
    run_preprocessing()

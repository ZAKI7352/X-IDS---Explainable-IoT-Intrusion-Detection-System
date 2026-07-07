# Explainable IoT Intrusion Detection System
## Using SHAP & LIME on the Gotham 2025 Dataset

**Author:** Mohammad Zaki (B01816555)  
**Programme:** MSc Cyber Security — University of the West of Scotland  
**Supervisor:** Dr Raja Ujjan

---

## Project Overview

This project designs, implements, and evaluates an **Explainable IoT Intrusion Detection System (X-IDS)** that combines high-performance machine learning classifiers with post-hoc explainability methods (SHAP and LIME). It directly addresses the opacity problem of black-box IDS models by producing transparent, quantifiably faithful, and deployment-relevant explanations of intrusion detection decisions.

---

## Project Structure

```
xids_project/
│
├── config.py                    # All project settings and paths
├── run_all.py                   # Master pipeline runner
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
├── scripts/
│   ├── 01_generate_dataset.py   # Synthetic Gotham 2025 dataset generation
│   ├── 02_data_profiling.py     # EDA and dataset profiling
│   ├── 03_preprocessing.py      # Full preprocessing pipeline + SMOTE
│   ├── 04_model_training.py     # Train all 4 classifiers
│   ├── 05_evaluation.py         # Comprehensive performance evaluation
│   ├── 06_shap_explainability.py# SHAP global + local explanations
│   ├── 07_lime_explainability.py# LIME instance-level explanations
│   ├── 08_xai_quality_metrics.py# Fidelity, Stability, Jaccard
│   └── 09_tradeoff_analysis.py  # Trilemma analysis + final report
│
├── data/                        # Generated datasets and splits
├── outputs/
│   ├── models/                  # Saved trained models (.pkl)
│   ├── plots/                   # All generated figures (.png)
│   ├── metrics/                 # JSON/CSV results files
│   ├── explanations/            # SHAP and LIME outputs
│   └── logs/                    # Run logs
└── reports/                     # Final summary CSV
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the complete pipeline
```bash
python run_all.py
```

### 3. Run individual stages
```bash
python run_all.py --stage 1    # Generate dataset only
python run_all.py --from 3     # Resume from preprocessing
python run_all.py --from 6 --to 8  # Run only explainability stages
```

### 4. Run individual scripts directly
```bash
cd xids_project
python scripts/01_generate_dataset.py
python scripts/02_data_profiling.py
# ... etc
```

---

## Pipeline Stages

| Stage | Script | Description |
|-------|--------|-------------|
| 1 | `01_generate_dataset.py` | Generates 50,000-sample synthetic IoT dataset mimicking Gotham 2025 with 7 attack categories |
| 2 | `02_data_profiling.py` | Full EDA: distributions, correlations, missing values, class balance |
| 3 | `03_preprocessing.py` | Missing value imputation, encoding, scaling, SMOTE, stratified split |
| 4 | `04_model_training.py` | Trains Decision Tree, Logistic Regression, Random Forest, Gradient Boosting |
| 5 | `05_evaluation.py` | Accuracy, Precision, Recall, F1, ROC-AUC, FPR, FNR + confusion matrices |
| 6 | `06_shap_explainability.py` | SHAP global feature importance + local waterfall + beeswarm plots |
| 7 | `07_lime_explainability.py` | LIME local surrogate explanations for diverse instances |
| 8 | `08_xai_quality_metrics.py` | Fidelity (R²), Perturbation Stability (Spearman ρ), Cross-explainer Jaccard |
| 9 | `09_tradeoff_analysis.py` | Radar chart, scatter plots, composite scoring, deployment recommendation |

---

## Models Trained

| Model | Type | Notes |
|-------|------|-------|
| Decision Tree | Interpretable Baseline | max_depth=8, Gini criterion |
| Logistic Regression | Interpretable Baseline | L2 regularisation, class_weight=balanced |
| Random Forest | Ensemble (Bagging) | 200 trees, max_depth=12 |
| Gradient Boosting | Ensemble (Boosting) | 200 estimators, lr=0.05 |

---

## XAI Quality Metrics

| Metric | Method | Interpretation |
|--------|--------|---------------|
| **Fidelity** | Weighted R² of LIME surrogate | How accurately the explanation represents the model |
| **Perturbation Stability** | Mean Spearman ρ across 30 noisy runs | Consistency of explanations under small input changes |
| **Cross-Explainer Agreement** | Jaccard coefficient (top-5 and top-10) | Feature overlap between SHAP and LIME rankings |

---

## Key Outputs

After running the full pipeline, the following outputs are produced:

- **28 plots** in `outputs/plots/` covering EDA, model evaluation, SHAP, LIME, and XAI quality
- **Trained models** in `outputs/models/` (4 `.pkl` files)
- **Evaluation results** in `outputs/metrics/evaluation_results.csv`
- **XAI quality scores** in `outputs/metrics/xai_quality_metrics.json`
- **Trade-off analysis** in `outputs/metrics/tradeoff_analysis.json`
- **Final summary** in `reports/final_results_summary.csv`

---

## Research Question

*How can SHAP and LIME be applied to machine-learning-based Intrusion Detection Systems trained on the Gotham 2025 IoT dataset to produce transparent, quantifiably faithful, and deployment-relevant explanations — and what trade-offs exist between detection performance, computational efficiency, and explanation quality in resource-constrained IoT environments?*

---

## References

- Hermosilla, P., Berríos, S. and Allende-Cid, H. (2025) 'Explainable AI for Forensic Analysis: A Comparative Study of SHAP and LIME in Intrusion Detection Models', *Applied Sciences*, 15(13).
- Mohale, V.Z. and Obagbuwa, I.C. (2025) 'Evaluating machine learning-based intrusion detection systems with explainable AI', *Frontiers in Computer Science*, 7.
- Ogunseyi, T.B. et al. (2026) 'Performance Analysis of Explainable Deep Learning-Based IDS for IoT Networks', *Sensors*, 26(2).
- Ribeiro, M.T., Singh, S. and Guestrin, C. (2016) '"Why Should I Trust You?": Explaining the Predictions of Any Classifier', *KDD 2016*.
- Wang, Y. et al. (2025) 'Enhancing AI transparency in IoT intrusion detection using explainable AI techniques', *Internet of Things*.

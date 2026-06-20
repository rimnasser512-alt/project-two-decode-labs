# 🔍 Data Science Project 2 — Supervised Learning: Fraud Detection Pipeline

**DecodeLabs Industrial Training Kit | Batch 2026**

---

## 🎯 Project Goal

Build a production-ready classification pipeline to detect fraudulent transactions in a highly imbalanced dataset — using SMOTE, Logistic Regression, and Random Forest, evaluated with Precision, Recall, and ROC-AUC (NOT accuracy).

---

## 📁 Project Structure

```
data_science_project2/
│
├── project2_fraud_detection.py    ← Main Python script (run this!)
├── model_comparison.csv           ← Output: comparison of both models
├── plot1_class_imbalance.png      ← Class imbalance visualization
├── plot2_model_evaluation.png     ← Confusion matrices + ROC curves
├── plot3_feature_importance.png   ← Random Forest feature importances
├── plot4_roc_comparison.png       ← Side-by-side ROC curve comparison
└── README.md                      ← This file
```

---

## 📦 Dataset

A **synthetic credit card fraud dataset** built to mirror the real-world structure:

| Property | Value |
|---|---|
| Total Transactions | ~28,000 |
| Legitimate | ~99.83% |
| Fraudulent | ~0.17% |
| Features | V1–V20 (numerical) + Amount |

> The real dataset requires a Kaggle account. This synthetic version is structurally identical and runs with zero setup.

---

## ⚠️ The Two Critical Traps This Project Avoids

### Trap #1 — The Accuracy Illusion
A model that always predicts "Legitimate" gets **99.83% accuracy** — but catches **zero fraud**.  
This project discards accuracy and uses **Precision, Recall, F1, and ROC-AUC** instead.

### Trap #2 — Data Leakage via SMOTE
SMOTE must **never** be applied before splitting the data.  
This project uses `imblearn.pipeline.Pipeline` so SMOTE only runs inside each cross-validation fold — never touching the test set.

---

## ✅ What This Project Does

### Phase 1 — Data Split (FIRST, before anything else)
```
Stratified Train/Test Split (80/20)
→ Preserves the 0.17% fraud ratio in both sets
→ Test set is sealed and never touched again
```

### Phase 2 — Pipeline 1: Logistic Regression
```
StandardScaler → SMOTE → LogisticRegression
```
| Step | Why |
|---|---|
| StandardScaler | LR is sensitive to feature scale — must normalize |
| SMOTE | Synthetically creates new fraud samples (interpolation, not duplication) |
| LogisticRegression | Fast, interpretable linear model |

**Tuned parameters (GridSearchCV):**
- `smote__k_neighbors`: [3, 5]
- `classifier__C` (regularization): [0.01, 0.1, 1.0]

### Phase 3 — Pipeline 2: Random Forest
```
SMOTE → RandomForestClassifier
```
| Step | Why |
|---|---|
| SMOTE | Balance classes before training |
| RandomForestClassifier | Ensemble of trees — immune to feature scaling |

> No StandardScaler needed — tree-based models partition features ordinally and are scale-invariant.

**Tuned parameters (GridSearchCV):**
- `smote__k_neighbors`: [3, 5]
- `classifier__n_estimators`: [100]
- `classifier__max_depth`: [10, 20, None]

### Phase 4 — Evaluation (on untouched test set)

| Metric | What it measures |
|---|---|
| **Precision** | When we flag fraud, are we right? (avoids false alarms) |
| **Recall** | Did we catch all the fraud? (missing fraud = direct loss) |
| **F1-Score** | Harmonic mean of Precision + Recall |
| **ROC-AUC** | Overall ability to separate fraud from legitimate |

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

### 2. Run the script
```bash
python project2_fraud_detection.py
```

### 3. Check outputs
- `model_comparison.csv` — side-by-side metrics for both models
- `plot1_*.png` to `plot4_*.png` — all visualizations

---

## 🛠️ Skills Demonstrated

- `imbalanced-learn` — SMOTE, imblearn Pipeline
- `scikit-learn` — Logistic Regression, Random Forest, GridSearchCV, StratifiedKFold
- `matplotlib` / `seaborn` — confusion matrix heatmaps, ROC curves
- Handling class imbalance (the right way)
- Preventing data leakage in ML pipelines
- Hyperparameter tuning with cross-validation
- Evaluating models with fraud-appropriate metrics

---

## 📚 Key Concepts Learned

- **Class Imbalance** — when one label dominates (99.83% vs 0.17%)
- **SMOTE** — Synthetic Minority Over-sampling: creates new fraud samples by interpolating between existing ones
- **Data Leakage** — when test data "leaks" into training (corrupts evaluation)
- **imblearn Pipeline** — safely isolates SMOTE within each CV fold
- **ROC-AUC** — measures how well a model separates two classes
- **Precision vs Recall trade-off** — catching fraud (recall) vs avoiding false alarms (precision)

---

*Built as part of the DecodeLabs Data Science Industrial Training Program.*

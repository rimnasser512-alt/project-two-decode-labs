# ============================================================
# DATA SCIENCE - PROJECT 2
# Supervised Learning: Fraud Detection Pipeline
# DecodeLabs Industrial Training Kit - Batch 2026
# ============================================================
# What this script does:
#   1. Loads a credit card fraud dataset (highly imbalanced)
#   2. Explores the class imbalance problem
#   3. Splits data FIRST (before any resampling - avoids leakage)
#   4. Builds TWO pipelines using imblearn:
#        - Logistic Regression (linear model)
#        - Random Forest (ensemble model)
#   5. Applies SMOTE inside the pipeline (leak-free)
#   6. Tunes hyperparameters with GridSearchCV
#   7. Evaluates using Precision, Recall, F1, and ROC-AUC
#      (NOT accuracy — accuracy is misleading on imbalanced data!)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)

# imblearn — the correct library for SMOTE inside pipelines
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline  # ← IMPORTANT: use imblearn, NOT sklearn

sns.set_theme(style="darkgrid")
plt.rcParams["figure.figsize"] = (10, 5)


# ============================================================
# STEP 1: CREATE A REALISTIC SYNTHETIC FRAUD DATASET
# ============================================================
# The real credit card fraud dataset requires a Kaggle account.
# We create a synthetic one with the SAME structure:
#   - 284,807 transactions
#   - Only 0.17% are fraudulent (extremely imbalanced)
#   - Features: V1-V20 (numerical), Amount, Class (0=legit, 1=fraud)
# ============================================================
print("=" * 60)
print("STEP 1: Creating Synthetic Fraud Dataset")
print("=" * 60)

np.random.seed(42)

N_LEGIT  = 28_000   # legitimate transactions
N_FRAUD  = 48       # fraud transactions (~0.17% ratio)
N_TOTAL  = N_LEGIT + N_FRAUD

# Generate legitimate transactions (normal spending patterns)
legit_features = np.random.randn(N_LEGIT, 20)       # V1-V20 near 0
legit_amount   = np.abs(np.random.exponential(50, N_LEGIT))  # small amounts
legit_labels   = np.zeros(N_LEGIT)

# Generate fraud transactions (unusual patterns — shifted features)
fraud_features = np.random.randn(N_FRAUD, 20) + 2.5  # shifted away from 0
fraud_amount   = np.abs(np.random.exponential(300, N_FRAUD)) # larger amounts
fraud_labels   = np.ones(N_FRAUD)

# Combine into one DataFrame
X_all = np.hstack([
    np.vstack([legit_features, fraud_features]),
    np.concatenate([legit_amount, fraud_amount]).reshape(-1, 1)
])
y_all = np.concatenate([legit_labels, fraud_labels])

feature_names = [f"V{i}" for i in range(1, 21)] + ["Amount"]
df = pd.DataFrame(X_all, columns=feature_names)
df["Class"] = y_all.astype(int)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\n✅ Dataset created!")
print(f"   Total transactions : {len(df):,}")
print(f"   Legitimate (0)     : {(df['Class']==0).sum():,}")
print(f"   Fraudulent  (1)    : {(df['Class']==1).sum():,}")
fraud_pct = df['Class'].mean() * 100
print(f"   Fraud rate         : {fraud_pct:.2f}%")


# ============================================================
# STEP 2: VISUALIZE THE CLASS IMBALANCE PROBLEM
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Visualizing Class Imbalance")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Bar chart of class distribution
counts = df["Class"].value_counts()
axes[0].bar(["Legitimate (0)", "Fraud (1)"],
            counts.values,
            color=["steelblue", "crimson"], edgecolor="black")
axes[0].set_title("Class Distribution\n(The Imbalance Problem)", fontsize=13)
axes[0].set_ylabel("Number of Transactions")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 100, f"{v:,}", ha="center", fontweight="bold")

# Amount distribution by class
df[df["Class"]==0]["Amount"].hist(bins=50, alpha=0.6, color="steelblue",
                                   label="Legitimate", ax=axes[1])
df[df["Class"]==1]["Amount"].hist(bins=50, alpha=0.8, color="crimson",
                                   label="Fraud", ax=axes[1])
axes[1].set_title("Transaction Amount Distribution\nby Class", fontsize=13)
axes[1].set_xlabel("Amount ($)")
axes[1].set_ylabel("Count")
axes[1].legend()

plt.tight_layout()
plt.savefig("plot1_class_imbalance.png", dpi=150)
plt.close()
print("✅ Saved: plot1_class_imbalance.png")


# ============================================================
# STEP 3: WHY ACCURACY IS MISLEADING — THE TRAP
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Demonstrating the Accuracy Trap")
print("=" * 60)

# If a model just predicts EVERYTHING as legitimate, it gets ~99.83% accuracy!
dummy_predictions = np.zeros(len(df))  # predict "0" (legitimate) for everyone
dummy_correct = (dummy_predictions == df["Class"].values).mean() * 100
print(f"\n⚠️  A model that ALWAYS predicts 'Legitimate':")
print(f"   Accuracy = {dummy_correct:.2f}%  ← Looks amazing but catches ZERO fraud!")
print(f"\n✅ This is why we use Precision, Recall, and ROC-AUC instead.")


# ============================================================
# STEP 4: SPLIT THE DATA (ALWAYS BEFORE SMOTE!)
# ============================================================
# Golden Rule: Split first, SMOTE later (only on training data)
# Use StratifiedSplit to preserve the 0.17% fraud ratio in both sets
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Train/Test Split (Stratified — BEFORE SMOTE)")
print("=" * 60)

X = df.drop("Class", axis=1)
y = df["Class"]

# stratify=y ensures the fraud ratio is the same in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✅ Data split complete:")
print(f"   Training set   : {len(X_train):,} rows | Fraud: {y_train.sum():.0f}")
print(f"   Test set       : {len(X_test):,} rows  | Fraud: {y_test.sum():.0f}")
print(f"\n   ⚠️  Test set stays UNTOUCHED — no SMOTE, no scaling applied to it!")


# ============================================================
# STEP 5: BUILD PIPELINE 1 — LOGISTIC REGRESSION
# ============================================================
# Pipeline order:
#   StandardScaler → SMOTE → LogisticRegression
# Scaler is needed because LR is sensitive to feature scale
# SMOTE is applied INSIDE the pipeline (no leakage!)
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Building Pipeline 1 — Logistic Regression")
print("=" * 60)

lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),        # Step 1: normalize features (μ=0, σ=1)
    ("smote",  SMOTE(random_state=42)),  # Step 2: synthetically balance classes
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))  # Step 3: train
])

# Hyperparameters to try for Logistic Regression
lr_param_grid = {
    "smote__k_neighbors": [3, 5],          # SMOTE: how many neighbors to use
    "classifier__C": [0.01, 0.1, 1.0],    # LR: regularization strength
}

# 5-fold cross-validation, scoring by ROC-AUC (correct metric for imbalanced data)
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_grid_search = GridSearchCV(
    lr_pipeline,
    lr_param_grid,
    cv=cv_strategy,
    scoring="roc_auc",    # optimize for fraud detection ability
    n_jobs=-1,            # use all CPU cores
    verbose=0
)

print("\n🔍 Running GridSearchCV for Logistic Regression...")
lr_grid_search.fit(X_train, y_train)
print(f"   Best params : {lr_grid_search.best_params_}")
print(f"   Best ROC-AUC (CV): {lr_grid_search.best_score_:.4f}")


# ============================================================
# STEP 6: BUILD PIPELINE 2 — RANDOM FOREST
# ============================================================
# Pipeline order:
#   SMOTE → RandomForestClassifier
# NO StandardScaler needed — tree-based models are scale-invariant
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Building Pipeline 2 — Random Forest")
print("=" * 60)

rf_pipeline = Pipeline([
    ("smote",      SMOTE(random_state=42)),            # balance classes
    ("classifier", RandomForestClassifier(random_state=42, n_jobs=-1))  # train
])

rf_param_grid = {
    "smote__k_neighbors":        [3, 5],         # SMOTE neighbors
    "classifier__n_estimators":  [100],           # number of trees
    "classifier__max_depth":     [10, 20, None],  # how deep each tree can grow
}

rf_grid_search = GridSearchCV(
    rf_pipeline,
    rf_param_grid,
    cv=cv_strategy,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0
)

print("\n🔍 Running GridSearchCV for Random Forest...")
rf_grid_search.fit(X_train, y_train)
print(f"   Best params : {rf_grid_search.best_params_}")
print(f"   Best ROC-AUC (CV): {rf_grid_search.best_score_:.4f}")


# ============================================================
# STEP 7: EVALUATE BOTH MODELS ON THE TEST SET
# ============================================================
# The test set was NEVER seen during training or SMOTE
# It still has the real imbalance — this is the true exam!
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Final Evaluation on Test Set")
print("=" * 60)

models = {
    "Logistic Regression": lr_grid_search.best_estimator_,
    "Random Forest":       rf_grid_search.best_estimator_,
}

results = {}

for model_name, model in models.items():
    print(f"\n{'─'*50}")
    print(f"  Model: {model_name}")
    print(f"{'─'*50}")

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]  # probability of fraud

    roc_auc = roc_auc_score(y_test, y_pred_prob)

    print(f"\n📊 Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=["Legitimate", "Fraud"]))
    print(f"   ROC-AUC Score: {roc_auc:.4f}")

    results[model_name] = {
        "y_pred":      y_pred,
        "y_pred_prob": y_pred_prob,
        "roc_auc":     roc_auc,
    }


# ============================================================
# STEP 8: VISUALIZATIONS
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Creating Evaluation Visualizations")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Model Evaluation — Fraud Detection", fontsize=15, fontweight="bold")

colors = {"Logistic Regression": "steelblue", "Random Forest": "darkorange"}

for idx, (model_name, res) in enumerate(results.items()):
    # ── Confusion Matrix ────────────────────────────────────
    cm = confusion_matrix(y_test, res["y_pred"])
    ax = axes[idx][0]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Pred: Legit", "Pred: Fraud"],
                yticklabels=["True: Legit", "True: Fraud"])
    ax.set_title(f"{model_name}\nConfusion Matrix", fontsize=12)

    # ── ROC Curve ───────────────────────────────────────────
    fpr, tpr, _ = roc_curve(y_test, res["y_pred_prob"])
    ax2 = axes[idx][1]
    ax2.plot(fpr, tpr, color=colors[model_name],
             label=f'ROC-AUC = {res["roc_auc"]:.3f}', linewidth=2)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate (Recall)")
    ax2.set_title(f"{model_name}\nROC Curve", fontsize=12)
    ax2.legend()
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])

plt.tight_layout()
plt.savefig("plot2_model_evaluation.png", dpi=150)
plt.close()
print("✅ Saved: plot2_model_evaluation.png")

# ── Feature Importance (Random Forest only) ─────────────
rf_best = rf_grid_search.best_estimator_
rf_classifier = rf_best.named_steps["classifier"]
importances = rf_classifier.feature_importances_
feat_imp_df = pd.DataFrame({
    "Feature":    X.columns,
    "Importance": importances
}).sort_values("Importance", ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_imp_df, x="Importance", y="Feature",
            palette="viridis", orient="h")
plt.title("Random Forest — Top 15 Feature Importances\n(Which features help detect fraud?)",
          fontsize=13)
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("plot3_feature_importance.png", dpi=150)
plt.close()
print("✅ Saved: plot3_feature_importance.png")

# ── ROC-AUC Comparison ──────────────────────────────────
plt.figure(figsize=(10, 6))
for model_name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_pred_prob"])
    plt.plot(fpr, tpr, color=colors[model_name], linewidth=2,
             label=f'{model_name} (AUC = {res["roc_auc"]:.3f})')
plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC = 0.5)")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate (Recall)", fontsize=12)
plt.title("ROC Curve Comparison\n(Higher = Better at Detecting Fraud)", fontsize=13)
plt.legend(fontsize=11)
plt.xlim([0, 1])
plt.ylim([0, 1])
plt.tight_layout()
plt.savefig("plot4_roc_comparison.png", dpi=150)
plt.close()
print("✅ Saved: plot4_roc_comparison.png")


# ============================================================
# STEP 9: MODEL COMPARISON SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Model Comparison Summary")
print("=" * 60)

from sklearn.metrics import precision_score, recall_score, f1_score

summary_rows = []
for model_name, res in results.items():
    summary_rows.append({
        "Model":     model_name,
        "Precision": round(precision_score(y_test, res["y_pred"]), 4),
        "Recall":    round(recall_score(y_test, res["y_pred"]), 4),
        "F1-Score":  round(f1_score(y_test, res["y_pred"]), 4),
        "ROC-AUC":   round(res["roc_auc"], 4),
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("model_comparison.csv", index=False)
print("\n📊 Final Model Comparison:")
print(summary_df.to_string(index=False))
print("\n✅ Saved: model_comparison.csv")


# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("✅ PROJECT 2 COMPLETE — SUMMARY")
print("=" * 60)
print("""
What we did:
  1. Created a synthetic fraud dataset (~0.17% fraud rate)
  2. Showed why plain Accuracy is MISLEADING (the dummy trap)
  3. Split data FIRST with StratifiedKFold (before SMOTE)
  4. Built Pipeline 1: StandardScaler → SMOTE → Logistic Regression
  5. Built Pipeline 2: SMOTE → Random Forest
  6. Used GridSearchCV to tune hyperparameters (leak-free!)
  7. Evaluated on UNTOUCHED test set using:
       • Precision  — when we flag fraud, are we right?
       • Recall     — did we catch all the fraud?
       • F1-Score   — balance of Precision & Recall
       • ROC-AUC    — overall fraud detection ability
  8. Created 4 visualizations
  9. Saved model comparison to model_comparison.csv
  
Key Lesson: SMOTE inside the imblearn Pipeline = ZERO data leakage.
""")

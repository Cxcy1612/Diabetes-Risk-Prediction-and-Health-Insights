from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from prediction.data_loader import load_supervised_dataset


RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


print("\n========== LITE MODEL EXPERIMENT ==========")

# =====================================================
# LOAD
# =====================================================

X, y = load_supervised_dataset("Diabetes_binary")

LEAKAGE = ["risk_score", "Diabetes_012"]
X = X.drop(columns=LEAKAGE, errors="ignore")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    stratify=y,
    test_size=0.2,
    random_state=RANDOM_STATE
)

# =====================================================
# FULL MODEL
# =====================================================

print("\nTraining FULL model...")

full_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

full_model.fit(X_train, y_train)

full_probs = full_model.predict_proba(X_test)[:, 1]
full_auc = roc_auc_score(y_test, full_probs)

print("FULL AUC:", round(full_auc, 4))


# =====================================================
# SHAP IMPORTANCE
# =====================================================

print("\nRunning SHAP importance...")

sample = X_train.sample(5000, random_state=42)

explainer = shap.TreeExplainer(full_model)
shap_values = explainer.shap_values(sample)

importance = np.abs(shap_values).mean(axis=0)

shap_rank = pd.DataFrame({
    "feature": X.columns,
    "importance": importance
}).sort_values("importance", ascending=False)

shap_rank.to_csv(RESULT_DIR / "shap_rank.csv", index=False)

print("\nTop features:")
print(shap_rank.head(10))


# =====================================================
# FEATURE ABLATION
# =====================================================

feature_counts = [5, 10, 15, 20]

results = [(X.shape[1], full_auc)]  # full first

for k in feature_counts:

    print(f"\nTraining Top {k} features...")

    top_features = shap_rank.head(k)["feature"].tolist()

    X_train_lite = X_train[top_features]
    X_test_lite = X_test[top_features]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_lite, y_train)

    probs = model.predict_proba(X_test_lite)[:, 1]
    auc = roc_auc_score(y_test, probs)

    results.append((k, auc))

    print(f"AUC ({k} features):", round(auc, 4))


df = pd.DataFrame(results, columns=["num_features", "AUC"])
df.to_csv(RESULT_DIR / "lite_vs_full.csv", index=False)


# =====================================================
# PERFORMANCE CURVE
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(df["num_features"], df["AUC"], marker="o")

plt.xlabel("Number of Features")
plt.ylabel("ROC-AUC")
plt.title("Performance vs Feature Count")
plt.grid()

plt.savefig(RESULT_DIR / "performance_vs_features.png", dpi=300)
plt.close()

print("\n Lite experiment complete.")

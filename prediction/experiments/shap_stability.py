from pathlib import Path
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from prediction.data_loader import load_supervised_dataset


print("\n========== SHAP STABILITY ==========")

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

X, y = load_supervised_dataset("Diabetes_binary")
X = X.drop(columns=["risk_score", "Diabetes_012"], errors="ignore")

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

top_features_all = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):

    print(f"\nFold {fold}")

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    sample = X_train.sample(3000, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    importance = np.abs(shap_values).mean(axis=0)

    ranked = pd.Series(
        importance,
        index=X.columns
    ).sort_values(ascending=False)

    top10 = ranked.head(10).index.tolist()

    top_features_all.extend(top10)


freq = pd.Series(top_features_all).value_counts()

freq.to_csv(RESULT_DIR / "shap_stability.csv")

print("\nFeature stability:")
print(freq.head(20))

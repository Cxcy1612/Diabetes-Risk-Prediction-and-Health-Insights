from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from xgboost import XGBClassifier

from prediction.data_loader import load_supervised_dataset


print("\n========== THRESHOLD TUNING ==========")

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

X, y = load_supervised_dataset("Diabetes_binary")
X = X.drop(columns=["risk_score", "Diabetes_012"], errors="ignore")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    stratify=y,
    test_size=0.2,
    random_state=42
)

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

probs = model.predict_proba(X_test)[:, 1]

thresholds = np.linspace(0.05, 0.95, 200)

fn_cost = 15
fp_cost = 3

costs = []

for t in thresholds:

    preds = (probs >= t).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    cost = fn * fn_cost + fp * fp_cost
    costs.append(cost)

best_idx = np.argmin(costs)
best_t = thresholds[best_idx]

print("\nBest threshold:", round(best_t, 3))
print("Minimum cost:", costs[best_idx])


# Plot
plt.figure(figsize=(8,5))

plt.plot(thresholds, costs)

plt.xlabel("Threshold")
plt.ylabel("Cost")
plt.title("Cost vs Threshold")

plt.grid()

plt.savefig(RESULT_DIR / "threshold_cost_curve.png", dpi=300)
plt.close()

print("\n Threshold tuning complete.")

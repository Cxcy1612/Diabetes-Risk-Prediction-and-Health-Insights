from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


from data_loader import load_supervised_dataset

from model_eval import (
    evaluate_classifier,
    generate_oof_predictions,
    multi_topk_report,
    plot_topk_curve,
    shap_analysis,
    pr_auc_report,
    cost_sensitive_threshold,
    evaluate_models_comparison
)

RANDOM_STATE = 42
TEST_SIZE = 0.2

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# =====================================================
# LOAD DATA
# =====================================================

def load_classification_data():
    X, y = load_supervised_dataset("Diabetes_binary")

    # 防止 leakage
    LEAKAGE_COLS = ["risk_score", "Diabetes_012"]
    X = X.drop(columns=LEAKAGE_COLS, errors="ignore")

    return X, y


# =====================================================
# TRAIN MODELS
# =====================================================

def train_models(X_train, y_train):

    models = {}

    print("\nTraining Logistic...")
    lr = LogisticRegression(max_iter=3000)
    lr.fit(X_train, y_train)
    models["Logistic"] = lr

    print("\nTraining SVM...")
    svm = CalibratedClassifierCV(LinearSVC())
    svm.fit(X_train, y_train)
    models["SVM"] = svm

    print("\nTraining RandomForest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_train, y_train)
    models["RandomForest"] = rf

    print("\nTraining XGBoost...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

    print("\nTraining LightGBM...")
    lgbm = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42
    )
    lgbm.fit(X_train, y_train)
    models["LightGBM"] = lgbm

    return models


# =====================================================
# PIPELINE
# =====================================================

def run_classification_pipeline():

    print("\n========== CLASSIFICATION ==========")

    X, y = load_classification_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        stratify=y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    models = train_models(X_train, y_train)
    evaluate_models_comparison(models, X_test, y_test)

    best_auc = -1
    best_model = None
    best_probs = None
    best_name = None

    # =====================================================
    # MODEL COMPARISON (by ROC-AUC on test)
    # =====================================================

    print("\n========== MODEL COMPARISON ==========")

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        probs = evaluate_classifier(model, X_test, y_test, threshold=0.5)

        auc = roc_auc_score(y_test, probs)
        print(f"{name} ROC-AUC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_probs = probs
            best_name = name

    print(f"\n⭐ BEST MODEL: {best_name} ({type(best_model).__name__}) | AUC={best_auc:.4f}")

    # =====================================================
    # SAVE MODEL + TEST PROBS
    # =====================================================

    joblib.dump(best_model, MODEL_DIR / "best_classifier.pkl")

    pd.DataFrame({
        "diabetes_probability": best_probs
    }).to_csv(BASE_DIR / "diabetes_probabilities.csv", index=False)

    print("\n✅ Model saved.")

    # =====================================================
    # ⭐⭐⭐⭐⭐ ADVANCED EVALUATION
    # =====================================================

    print("\n========== ADVANCED EVALUATION ==========")

    # 1) OOF (CV-based) probabilities on FULL dataset (more stable)
    oof_probs = generate_oof_predictions(best_model, X, y)

    # 2) Multi Top-K (Top 5/10/20) + Lift
    multi_topk_report(y, oof_probs, ks=(0.05, 0.10, 0.20))

    # 3) Screening curve
    plot_topk_curve(y, oof_probs)

    # 4) PR-AUC + Recall
    pr_auc_report(y_test, best_probs)

    # 5) Cost-sensitive threshold tuning
    best_t = cost_sensitive_threshold(
        y_test,
        best_probs,
        fn_cost=15,
        fp_cost=3
    )

    print("\n========== FINAL REPORT @ BEST THRESHOLD ==========")
    evaluate_classifier(best_model, X_test, y_test, threshold=best_t)

    # 7) SHAP
    shap_analysis(best_model, X)


if __name__ == "__main__":
    run_classification_pipeline()


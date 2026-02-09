import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    average_precision_score,
    precision_recall_curve,
    recall_score,
    precision_score
)

# =====================================================
# PATH SETUP
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


# =====================================================
# BASIC CLASSIFICATION METRICS
# =====================================================

def evaluate_classifier(model, X_test, y_test, threshold: float = 0.5):
    """
    Basic hold-out evaluation on a given test set.
    Assumes binary classification with positive class = 1.
    """

    # Probabilities (for AUC, PR-AUC, threshold tuning)
    probs = _get_positive_probs(model, X_test)

    # Hard predictions with chosen threshold
    preds = (probs >= threshold).astype(int)

    print("\n========== CLASSIFICATION RESULTS ==========")
    print("Threshold:", round(threshold, 4))
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("F1:", round(f1_score(y_test, preds), 4))
    print("Recall:", round(recall_score(y_test, preds), 4))
    print("Precision:", round(precision_score(y_test, preds), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
    print("PR-AUC:", round(average_precision_score(y_test, probs), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    return probs


def _get_positive_probs(model, X):
    """
    Robustly obtain positive-class probabilities.
    - Prefer predict_proba
    - Fallback to decision_function + sigmoid (rough calibration)
    """
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        # handle shape: (n,2) or (n,) edge cases
        if p.ndim == 2:
            return p[:, 1]
        return p.astype(float)

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X).astype(float)
        # convert scores -> pseudo-probabilities via sigmoid
        return 1.0 / (1.0 + np.exp(-scores))

    raise AttributeError("Model must support predict_proba or decision_function for probability outputs.")


# =====================================================
# OOF CROSS VALIDATION (STRATIFIED) + SAVE
# =====================================================

def generate_oof_predictions(model, X, y, n_splits: int = 5):
    """
    Out-of-fold probabilities using StratifiedKFold.
    Each sample gets a prediction from a model that did NOT train on it.
    """

    print("\nGenerating OOF predictions...")

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    oof_probs = np.zeros(len(X), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        print(f"Fold {fold}")

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]

        m = clone(model)  # ⭐ 更严谨：每折一个全新模型
        m.fit(X_train, y_train)

        oof_probs[val_idx] = _get_positive_probs(m, X_val)

    auc = roc_auc_score(y, oof_probs)
    pr_auc = average_precision_score(y, oof_probs)

    print("\nOOF ROC-AUC:", round(auc, 4))
    print("OOF PR-AUC :", round(pr_auc, 4))

    save_path = RESULTS_DIR / "oof_predictions.csv"
    pd.DataFrame({"oof_probability": oof_probs}).to_csv(save_path, index=False)
    print(f"\nOOF predictions saved to: {save_path}")

    return oof_probs


# =====================================================
# MULTI TOP-K REPORT + LIFT (SAVE CSV)
# =====================================================

def multi_topk_report(y, probs, ks=(0.05, 0.10, 0.20)):
    """
    Report capture rate and lift at multiple screening budgets (Top-K%).
    Saves to results/multi_topk.csv
    """

    print("\n========== MULTI TOP-K ==========")

    df = pd.DataFrame({"prob": probs, "actual": y}).sort_values("prob", ascending=False)
    total_cases = df["actual"].sum()

    if total_cases == 0:
        raise ValueError("No positive cases found in y; cannot compute capture rates.")

    rows = []
    for k in ks:
        cutoff = max(1, int(len(df) * k))
        captured = df.iloc[:cutoff]["actual"].sum()

        capture_rate = captured / total_cases
        lift = capture_rate / k  # lift vs random screening

        rows.append({
            "Top_%": int(k * 100),
            "Capture_Rate": round(float(capture_rate), 4),
            "Lift_vs_Random": round(float(lift), 4),
            "Captured_Cases": int(captured),
            "Total_Positive_Cases": int(total_cases),
            "Screened_People": int(cutoff),
            "Total_People": int(len(df)),
        })

        print(f"Top {int(k*100)}% → Capture={capture_rate:.3f} | Lift={lift:.2f}x "
              f"(captured {int(captured)}/{int(total_cases)})")

    table = pd.DataFrame(rows)
    save_path = RESULTS_DIR / "multi_topk.csv"
    table.to_csv(save_path, index=False)
    print(f"Multi Top-K table saved to: {save_path}")

    return table


# =====================================================
# TOP-K CURVE (SAVE FIG)
# =====================================================

def plot_topk_curve(y, probs, save_name: str = "topk_curve.png"):
    """
    Screening curve: x = population screened, y = cases captured.
    """

    print("\nPlotting Top-K curve...")

    order = np.argsort(-probs)
    y_sorted = y.iloc[order].to_numpy()

    total = y_sorted.sum()
    if total == 0:
        raise ValueError("No positive cases found in y; cannot plot Top-K curve.")

    capture = np.cumsum(y_sorted) / total
    population = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

    plt.figure(figsize=(7, 7))
    plt.plot(population, capture, label="Model")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")

    plt.xlabel("Population screened")
    plt.ylabel("Diabetes cases captured")
    plt.title("Top-K Screening Curve")

    plt.legend()
    plt.grid()

    save_path = RESULTS_DIR / save_name
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Top-K curve saved to: {save_path}")


# =====================================================
# PR-AUC REPORT + PR CURVE (SAVE FIG)
# =====================================================

def pr_auc_report(y, probs, save_name: str = "pr_curve.png"):
    """
    Computes PR-AUC and Recall@0.5, and saves PR curve figure.
    """

    print("\n========== PR METRICS ==========")

    pr_auc = average_precision_score(y, probs)
    preds_05 = (probs >= 0.5).astype(int)
    rec_05 = recall_score(y, preds_05)

    print("PR-AUC:", round(pr_auc, 4))
    print("Recall @0.5:", round(rec_05, 4))

    precision, recall, _ = precision_recall_curve(y, probs)

    plt.figure(figsize=(7, 7))
    plt.plot(recall, precision, label=f"PR curve (AP={pr_auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid()
    plt.legend()

    save_path = RESULTS_DIR / save_name
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"PR curve saved to: {save_path}")

    return float(pr_auc), float(rec_05)


# =====================================================
# COST-SENSITIVE THRESHOLD TUNING
# =====================================================

def cost_sensitive_threshold(
    y,
    probs,
    fn_cost: float = 10.0,
    fp_cost: float = 2.0,
    n_grid: int = 200,
    save_name: str = "threshold_cost_curve.png"
):
    """
    Find threshold minimising expected cost:
        cost = FN * fn_cost + FP * fp_cost

    Also saves a cost-vs-threshold curve.
    Returns best threshold.
    """

    print("\n========== COST SENSITIVE THRESHOLD ==========")

    thresholds = np.linspace(0.01, 0.99, n_grid)

    best_cost = float("inf")
    best_t = 0.5

    costs = []
    recalls = []
    precisions = []
    f1s = []

    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, preds).ravel()

        cost = fn * fn_cost + fp * fp_cost
        costs.append(cost)

        rec = recall_score(y, preds)
        prec = precision_score(y, preds, zero_division=0)
        f1v = f1_score(y, preds, zero_division=0)

        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1v)

        if cost < best_cost:
            best_cost = cost
            best_t = float(t)

    print(f"Best threshold: {best_t:.3f}")
    print(f"Minimum cost : {best_cost:.2f}  (FN_cost={fn_cost}, FP_cost={fp_cost})")

    # Plot cost curve
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, costs, label="Expected cost")
    plt.xlabel("Threshold")
    plt.ylabel("Cost = FN*fn_cost + FP*fp_cost")
    plt.title("Cost vs Threshold")
    plt.grid()
    plt.legend()

    save_path = RESULTS_DIR / save_name
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Cost curve saved to: {save_path}")

    # Print metrics at best threshold
    preds_best = (probs >= best_t).astype(int)
    cm = confusion_matrix(y, preds_best)
    print("\n--- Metrics @ Best Threshold ---")
    print("Precision:", round(precision_score(y, preds_best, zero_division=0), 4))
    print("Recall   :", round(recall_score(y, preds_best), 4))
    print("F1       :", round(f1_score(y, preds_best, zero_division=0), 4))
    print("Confusion Matrix:\n", cm)

    # Save a small table
    df = pd.DataFrame({
        "threshold": thresholds,
        "cost": costs,
        "precision": precisions,
        "recall": recalls,
        "f1": f1s
    })
    df_path = RESULTS_DIR / "threshold_grid_metrics.csv"
    df.to_csv(df_path, index=False)
    print(f"Threshold grid metrics saved to: {df_path}")

    return best_t


# =====================================================
# SHAP EXPLAINABILITY (DISTINCTION VERSION)
# =====================================================

def shap_analysis(model, X, sample_size: int = 5000):
    """
    Distinction-level SHAP suite:

    Generates:
    ✔ summary plot
    ✔ bar importance plot
    ✔ dependence plot (top feature)
    ✔ force plot (HTML)
    ✔ interaction plot (if supported)

    Works automatically for:
    - XGBoost
    - LightGBM
    - RandomForest
    - Logistic
    """

    print("\n========== SHAP EXPLAINABILITY ==========")

    import warnings
    warnings.filterwarnings("ignore")

    # ==============================
    # SAMPLE (memory safe)
    # ==============================

    n = min(sample_size, len(X))
    X_sample = X.sample(n, random_state=RANDOM_STATE)

    # ==============================
    # SELECT EXPLAINER
    # ==============================

    model_name = type(model).__name__.lower()

    try:

        # Tree models (FAST)
        if any(k in model_name for k in [
            "xgb", "lgbm", "lightgbm",
            "forest", "gbm", "gradient"
        ]):

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)

        # Linear
        elif any(k in model_name for k in [
            "logistic", "linear", "svc", "svm"
        ]):

            explainer = shap.LinearExplainer(
                model,
                X_sample,
                feature_perturbation="interventional"
            )

            shap_values = explainer.shap_values(X_sample)

        else:
            raise RuntimeError("Unknown model → fallback KernelExplainer")

    except Exception as e:

        print("Fast SHAP failed → using KernelExplainer (slow)")
        print("Reason:", e)

        X_bg = X_sample.sample(min(200, len(X_sample)),
                               random_state=RANDOM_STATE)

        def f(x):
            return _get_positive_probs(
                model,
                pd.DataFrame(x, columns=X.columns)
            )

        explainer = shap.KernelExplainer(f, X_bg)

        shap_values = explainer.shap_values(
            X_sample.iloc[:500],
            nsamples=200
        )

        X_sample = X_sample.iloc[:500]

    # ==============================
    # FIX SHAP SHAPE (binary bug)
    # ==============================

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # =====================================================
    # ⭐ 1. SUMMARY PLOT
    # =====================================================

    print("Saving SHAP summary...")

    shap.summary_plot(shap_values, X_sample, show=False)

    plt.savefig(
        RESULTS_DIR / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # =====================================================
    # ⭐ 2. BAR IMPORTANCE (VERY IMPORTANT)
    # =====================================================

    print("Saving SHAP bar plot...")

    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False
    )

    plt.savefig(
        RESULTS_DIR / "shap_bar.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # =====================================================
    # ⭐ 3. DEPENDENCE PLOT (TOP FEATURE)
    # =====================================================

    print("Saving dependence plot...")

    top_feature = X_sample.columns[
        np.abs(shap_values).mean(axis=0).argmax()
    ]

    shap.dependence_plot(
        top_feature,
        shap_values,
        X_sample,
        show=False
    )

    plt.savefig(
        RESULTS_DIR / "shap_dependence.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"Top feature detected: {top_feature}")

    # =====================================================
    # ⭐ 4. FORCE PLOT (HTML)
    # =====================================================

    print("Saving force plot...")

    try:

        force = shap.force_plot(
            explainer.expected_value,
            shap_values[0],
            X_sample.iloc[0],
            matplotlib=False
        )

        shap.save_html(
            str(RESULTS_DIR / "force_plot.html"),
            force
        )

    except Exception as e:
        print("Force plot skipped:", e)

    # =====================================================
    # ⭐⭐⭐⭐⭐ 5. INTERACTION PLOT (DISTINCTION LEVEL)
    # =====================================================

    print("Attempting interaction plot...")

    try:

        interaction_vals = explainer.shap_interaction_values(X_sample)

        if isinstance(interaction_vals, list):
            interaction_vals = interaction_vals[1]

        shap.summary_plot(
            interaction_vals,
            X_sample,
            show=False
        )

        plt.savefig(
            RESULTS_DIR / "shap_interactions.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

        print("Interaction plot saved.")

    except Exception:
        print("Interaction plot not supported by this model.")

    print("\n✅ SHAP explainability complete.")


# =====================================================
# REGRESSION METRICS
# =====================================================

def evaluate_regressor(model, X_test, y_test):

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    print("\n========== REGRESSION RESULTS ==========")
    print("RMSE:", round(float(rmse), 4))
    print("R²:", round(float(r2_score(y_test, preds)), 4))

    return preds

# =====================================================
# MODEL COMPARISON (NEW - DO NOT DELETE EXISTING CODE)
# =====================================================

def evaluate_models_comparison(models, X_test, y_test, threshold: float = 0.5):
    """
    Evaluate multiple models and generate:

    - metrics table
    - bar comparison plot
    - confusion matrices for each model
    """

    print("\n========== MODEL COMPARISON ==========")

    rows = {}

    for name, model in models.items():

        probs = _get_positive_probs(model, X_test)
        preds = (probs >= threshold).astype(int)

        rows[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "F1": f1_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probs),
            "PR-AUC": average_precision_score(y_test, probs)
        }

        _save_confusion_matrix(name, y_test, preds)

    metrics_df = pd.DataFrame(rows).T.sort_values("ROC-AUC", ascending=False)

    save_path = RESULTS_DIR / "model_metrics.csv"
    metrics_df.to_csv(save_path)

    print(f"Metrics saved to: {save_path}")

    _plot_model_comparison(metrics_df)

    return metrics_df


# =====================================================
# CONFUSION MATRIX HELPER
# =====================================================

def _save_confusion_matrix(model_name, y_true, preds):

    cm = confusion_matrix(y_true, preds)

    plt.figure(figsize=(5,4))

    plt.imshow(cm, interpolation='nearest')
    plt.title(f"{model_name} Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["No Diabetes", "Diabetes"])
    plt.yticks(tick_marks, ["No Diabetes", "Diabetes"])

    thresh = cm.max() / 2.

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i,
                format(cm[i, j], 'd'),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("Actual")
    plt.xlabel("Predicted")

    save_path = RESULTS_DIR / f"{model_name}_confusion_matrix.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"{model_name} confusion matrix saved.")


# =====================================================
# MODEL BAR CHART
# =====================================================

def _plot_model_comparison(metrics_df):

    plt.figure(figsize=(12,7))

    metrics_df.plot(
        kind="bar",
        ax=plt.gca()
    )

    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=0)

    plt.grid(axis="y")

    save_path = RESULTS_DIR / "model_comparison.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Model comparison chart saved.")

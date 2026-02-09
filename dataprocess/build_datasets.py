from sklearn.preprocessing import StandardScaler
import pandas as pd
from config import TARGET


# =====================================================
# BUILD SUPERVISED DATASET
# =====================================================

def build_supervised_dataset(train_df, test_df, save_path):

    final_df = pd.concat([train_df, test_df], axis=0)

    # =====================================================
    # TARGET ENGINEERING
    # =====================================================

    if "Diabetes_012" not in final_df.columns:
        raise ValueError("Diabetes_012 column not found.")

    #  Binary classification target
    final_df["Diabetes_binary"] = (final_df["Diabetes_012"] == 2).astype(int)

    # =====================================================
    #  REGRESSION TARGET (Risk Score)
    # =====================================================

    REQUIRED_COLS = ["BMI", "HighBP", "HighChol", "GenHlth", "Age"]

    missing = [c for c in REQUIRED_COLS if c not in final_df.columns]
    if missing:
        raise ValueError(f"Missing columns for risk_score: {missing}")

    #  Composite metabolic risk proxy
    final_df["risk_score"] = (
        final_df["BMI"] * 0.35 +
        final_df["HighBP"] * 15 +
        final_df["HighChol"] * 15 +
        final_df["GenHlth"] * 8 +
        final_df["Age"] * 0.2
    )

    # =====================================================
    # DROP ORIGINAL LABEL (VERY IMPORTANT)
    # =====================================================

    final_df.drop(columns=["Diabetes_012"], inplace=True)

    print("\nTarget Distribution:")
    print(final_df["Diabetes_binary"].value_counts(normalize=True))

    print("\nRisk Score Summary:")
    print(final_df["risk_score"].describe())

    # =====================================================
    # SAVE
    # =====================================================

    save_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_parquet(save_path, index=False)

    print(f"\n Supervised dataset saved to:\n{save_path}")
    print(f"Shape: {final_df.shape}")


# =====================================================
# BUILD CLUSTERING DATASET
# =====================================================

def build_clustering_dataset(df, save_path):

    df = df.copy()

    DROP_COLS = ["Diabetes_binary", "risk_score", "Diabetes_012"]

    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cluster_df = pd.DataFrame(X_scaled, columns=X.columns)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cluster_df.to_parquet(save_path, index=False)

    print(f"\n Clustering dataset saved to:\n{save_path}")
    print(f"Shape: {cluster_df.shape}")

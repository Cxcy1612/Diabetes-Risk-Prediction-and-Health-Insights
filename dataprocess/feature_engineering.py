import pandas as pd


def create_features(df: pd.DataFrame):

    df = df.copy()

    # ========= BMI Risk =========
    df["BMI_Risk"] = pd.cut(
        df["BMI"],
        bins=[0, 18.5, 25, 30, 100],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # ========= Health Burden =========
    df["HealthBurden"] = df["MentHlth"] + df["PhysHlth"]

    # ========= Lifestyle Risk =========
    df["LifestyleRisk"] = (
        df["Smoker"]
        + (1 - df["PhysActivity"])
        + (1 - df["Fruits"])
        + (1 - df["Veggies"])
        + df["HvyAlcoholConsump"]
    )

    return df

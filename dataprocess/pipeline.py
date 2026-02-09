from config import RAW_DATA, SUPERVISED_DATA, CLUSTER_DATA, TARGET

import pandas as pd

from data_understanding import run_data_understanding
from preprocess import load_data, basic_cleaning
from feature_engineering import create_features
from imbalance import balance_with_smote
from build_datasets import (
    build_supervised_dataset,
    build_clustering_dataset
)


def main():

    print("\n==============================")
    print(" AI / Data Mining Pipeline")
    print("==============================")

    # =================================================
    # LOAD DATA (只一次！！！)
    # =================================================

    df = load_data(RAW_DATA)

    # =================================================
    # RAW EDA
    # =================================================

    run_data_understanding(
        df,
        TARGET,
        stage="raw"
    )

    # =================================================
    # CLEAN
    # =================================================

    df = basic_cleaning(df)

    run_data_understanding(
        df,
        TARGET,
        stage="post_clean"
    )

    # =================================================
    # FEATURE ENGINEERING
    # =================================================

    df = create_features(df)

    # =================================================
    # IMBALANCE
    # =================================================

    train_balanced, test_set = balance_with_smote(df)

    # =================================================
    # SAVE DATASETS
    # =================================================

    build_supervised_dataset(
        train_balanced,
        test_set,
        SUPERVISED_DATA
    )

    build_clustering_dataset(
        df,
        CLUSTER_DATA
    )

    print("\n PIPELINE COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()

